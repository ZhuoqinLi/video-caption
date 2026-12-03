from collections import defaultdict


class CompactPlanes:
    def __init__(self, capacity, depth, scratch, group_ends=None):
        ends = tuple(end - 1 for end in group_ends) if group_ends else (depth - 1,)
        self.capacity, self.scratch = capacity, scratch
        self.plane_indices = {end: group for group, end in enumerate(ends)}
        self.depth_map = tuple(next(end for end in ends if end >= step) for step in range(depth))
        self.scratch_offsets = {step: len(ends) * capacity + index * scratch
                                for index, step in enumerate(step for step in range(depth)
                                                            if step not in self.plane_indices)}
        self.size = len(ends) * capacity + (depth - len(ends)) * scratch
        self.active = {}
        self.free = list(range(scratch - 1, -1, -1))

    def sync(self, requests):
        live = dict.fromkeys(node.slot for request in requests for node in request.all_nodes
                             if node.slot is not None and node.position >= len(request.prompt))
        for slot in self.active.keys() - live.keys():
            self.free.append(self.active.pop(slot))
        for slot in live:
            if slot not in self.active:
                self.active[slot] = self.free.pop()

    def index(self, slot, depth):
        if depth in self.plane_indices:
            return self.plane_indices[depth] * self.capacity + slot
        return self.scratch_offsets[depth] + self.active[slot]


class PromptProtectedPlanes(CompactPlanes):
    def __init__(self, capacity, prompt_capacity, scratch, depth=4):
        super().__init__(capacity, depth, scratch, (depth // 2, depth))
        self.representatives = self.depth_map
        self.prompt_capacity = prompt_capacity
        self.generated_capacity = capacity - prompt_capacity
        self.generated_offset = depth * prompt_capacity
        self.scratch_base = self.generated_offset + 2 * self.generated_capacity
        self.size = self.scratch_base + (depth - 2) * scratch

    def index(self, slot, depth):
        if slot < self.prompt_capacity:
            return depth * self.prompt_capacity + slot
        if depth in self.plane_indices:
            return self.generated_offset + self.plane_indices[depth] * self.generated_capacity + slot - self.prompt_capacity
        return self.scratch_base + self.scratch_offsets[depth] - 2 * self.capacity + self.active[slot]


def recurrent_rows(rows, requests, capacity, representatives, protect_prompt, fuse, compact=None, *, reuse_shared=False):
    owners = {node: request for request in requests for node in request.all_nodes}
    if compact:
        compact.sync(requests)
    buckets = defaultdict(list)
    shared_prefixes = {}
    for nodes, entries in rows:
        request = owners[nodes[0]]
        depth = nodes[0].depth
        plane = representatives[depth]
        native_offset, shared_offset = depth * capacity, plane * capacity
        committed = len(request.history) - 1
        prompt = len(request.prompt)
        prompt_root = request.root.position == prompt - 1
        shared, local = [], []
        first = 0
        prefix = None
        if reuse_shared and not protect_prompt:
            prefix_key = request, plane
            if prefix_key not in shared_prefixes:
                offset = compact.plane_indices[plane] * capacity if compact else shared_offset
                shared_prefixes[prefix_key] = [slot + offset for slot, _, _ in entries[:committed]]
            shared = prefix = shared_prefixes[prefix_key]
            first = committed
        for index, (slot, begin, end) in enumerate(entries[first:] if first else entries, first):
            last_prompt = prompt_root and slot == request.root.slot
            stable = index < committed or last_prompt
            native_prompt = protect_prompt and (index < min(committed, prompt) or last_prompt)
            if stable and not native_prompt:
                key_slot = compact.index(slot, plane) if compact else slot + shared_offset
                if shared is prefix:
                    shared = shared.copy()
                shared.append(key_slot)
            else:
                native = compact.index(slot, depth) if compact else slot + native_offset
                local.append((native, begin, end))
        writes = [compact.index(node.slot, depth) if compact else node.slot + native_offset for node in nodes]
        bucket = (request, plane) if fuse else (request, plane, depth)
        buckets[bucket].append((nodes, shared, local, writes, request.root.end))

    packed = []
    for group in buckets.values():
        queries, writes, locals_, offsets = [], [], [], []
        shift = 0

        def emit():
            packed.append((queries, writes, [(slot, -1, shift) for slot in group[0][1]] + locals_, offsets))

        for nodes, _, local, group_writes, span in group:
            if queries and len(queries) + len(nodes) > 16:
                emit()
                queries, writes, locals_, offsets = [], [], [], []
                shift = 0
            queries.extend(nodes)
            writes.extend(group_writes)
            offsets.extend([shift] * len(nodes))
            locals_.extend((slot, begin + shift if begin >= 0 else shift, end + shift) for slot, begin, end in local)
            shift += span
        if queries:
            emit()
    return packed
