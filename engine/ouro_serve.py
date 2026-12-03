import argparse
from collections import Counter, defaultdict, deque
from contextlib import nullcontext
import csv
from decimal import Decimal
from hashlib import blake2b
import importlib
import json
import math
import os
from pathlib import Path
import re
from time import perf_counter, sleep

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from diagnostics import SEED, draw, probability, prompts
from flushguard_trace import measure, readiness
from ouro_rows import OuroRows
from planefuse_profile import PhaseProfile, RowPackTiming, stage


DEFER_MODES = {'fill_defer8': (8,), 'fill_defer48': (4, 8)}
PACK_POLICIES = ('pack', 'pack_retain', 'pack_probability', 'pack_suffix', 'pack_value')
MODES = (*PACK_POLICIES, 'fill', 'fill_mature', 'fill_rcba', *DEFER_MODES, 'ar')
NODE_BUDGET = 17
NUMBER = r'[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)'
FINAL_NUMBER = re.compile(r'(?:\bthe (?:final )?answer is\s*:?|####)\s*\$?(' + NUMBER + r')(?=\.(?:\s|$)|\s*\n|$)', re.I)
FINAL_STOP = re.compile(r'\bthe (?:final )?answer is\s*:?\s*\$?' + NUMBER + r'\.(?=\s)|####\s*\$?' + NUMBER + r'\s*\n', re.I)
QUESTION_STOP = re.compile(r'\n\s*(?:Question:|Q:)')
ROW_TYPES = ('wake_verify_rows', 'wasted_rejected_rows')
DEFER_COUNTERS = ('deferred_subtrees', 'deferred_hits', 'resumes', 'resumed_from_depth',
                  'resume_remaining_loops', 'resume_completed', 'resume_wait_s', 'shallower_reactivations')


class Node:
    def __init__(self, slot, token, position, parent, score):
        self.slot, self.token, self.position, self.parent, self.score = slot, token, position, parent, score
        self.depth = 0
        self.children, self.heads = {}, {}
        self.hidden = self.mixed = self.remaining = None
        self.embed = self.mature_hidden = None
        self.codas = set()
        self.updated = set()
        self.preferred = None
        self.deferred = False
        self.core_done = False
        self.retained_depth = 0


class Request:
    def __init__(self, entry, slots, start, prompt_slots=None):
        self.ident, self.prompt = entry['id'], entry['token_ids']
        self.generation_limit = entry.get('max_new_tokens')
        self.free = slots
        self.prompt_free = slots if prompt_slots is None else prompt_slots
        self.history = [self.prompt_free.pop() for _ in self.prompt]
        self.root = Node(self.history[-1], self.prompt[-1], len(self.prompt) - 1, None, 1.)
        self.all_nodes = {self.root: None}
        self.tokens, self.times = [], []
        self.path, self.prob = [], []
        self.start = start
        self.recovered = self.corrected = self.drafted = self.accepted = 0
        self.work = self.mature_work = self.rows = self.epochs = 0
        self.ledger = []
        self.useful = bytearray([1])
        self.root.work_id = 0
        self.coda_rows = self.rcba_replacements = 0
        self.blocked = set()
        self.defer_work = Counter()
        self.resume_since = None
        self.edits = self.edit_trials = self.edit_gain = 0
        self.retained_hits = self.retained_loops = 0
        self.finished = None
        self.history_planes = {}
        self.committed_depths = Counter()

    def child(self, parent, token, weight=1.):
        if token not in parent.children:
            node = Node(None, token, parent.position + 1, parent, parent.score * weight)
            node.work_id = len(self.useful)
            self.useful.append(0)
            parent.children[token] = node
            self.all_nodes[node] = None
        return parent.children[token]

    def count_row(self, nodes):
        self.ledger.append((nodes[0].depth, tuple(node.work_id for node in nodes)))
        self.rows += 1
        self.work += len(nodes)

    def row_breakdown(self):
        output = dict.fromkeys(ROW_TYPES, 0)
        output.update(useful_native_cells=0, rejected_native_cells=0, rejected_cells_d9_32=0,
                      coda_rows=self.coda_rows, rcba_replacements=self.rcba_replacements,
                      **{key: self.defer_work[key] for key in DEFER_COUNTERS})
        for depth, nodes in self.ledger:
            kept = sum(self.useful[node] for node in nodes)
            output[ROW_TYPES[not kept]] += 1
            output['useful_native_cells'] += kept
            rejected = len(nodes) - kept
            output['rejected_native_cells'] += rejected
            if depth >= 8:
                output['rejected_cells_d9_32'] += rejected
        return output

    def allocate(self, node):
        if node.slot is None:
            node.slot = self.free.pop()
        return node.slot

    def prefix(self, node):
        tail = []
        while node is not self.root:
            tail.append(node.token)
            node = node.parent
        return self.prompt + self.tokens[:self.root.position + 1 - len(self.prompt)] + tail[::-1]

    def subtree(self, node):
        yield node
        for child in node.children.values():
            yield from self.subtree(child)

    def prune(self, keep):
        for node in list(self.all_nodes):
            if node in keep:
                continue
            if node.parent is not None and node.parent.children.get(node.token) is node:
                del node.parent.children[node.token]
            del self.all_nodes[node]
            if node.slot is not None and node.slot not in self.history:
                self.free.append(node.slot)
            node.heads.clear()
            node.hidden = node.mixed = node.remaining = None
            node.embed = node.mature_hidden = None
        if self.blocked:
            self.blocked.intersection_update(self.all_nodes)

    def release(self):
        self.prune(set())
        if self.free is self.prompt_free:
            self.free.extend(self.history)
        else:
            self.prompt_free.extend(self.history[:len(self.prompt)])
            self.free.extend(self.history[len(self.prompt):])
        self.history.clear()
        self.path.clear()
        self.prob.clear()

    def rebase(self, node, keep):
        path = []
        parent = node
        while parent is not self.root:
            path.append(self.allocate(parent))
            if parent.core_done:
                self.history_planes[parent.slot] = parent.depth - 1
            parent = parent.parent
        if parent.core_done:
            self.history_planes[parent.slot] = parent.depth - 1
        self.history.extend(reversed(path))
        self.prune(keep)
        if node.score:
            for descendant in keep - {node}:
                descendant.score /= node.score
                descendant.retained_depth = max(descendant.retained_depth, descendant.depth)
        node.parent, node.score = None, 1.
        self.root = node

    def publish(self, nodes):
        if nodes:
            now = perf_counter()
            for node in nodes:
                self.useful[node.work_id] = 1
                self.tokens.append(node.token)
                if node.retained_depth:
                    self.retained_hits += 1
                    self.retained_loops += node.retained_depth
            self.times.extend([now] * len(nodes))


def suffixes(prefix, maximum, width, minimum=1):
    best, matches = 0, []
    for previous in range(len(prefix) - 2, -1, -1):
        if prefix[previous] != prefix[-1]:
            continue
        length = 1
        while length < maximum and previous >= length and prefix[previous - length] == prefix[-1 - length]:
            length += 1
        if length >= best:
            if length > best:
                best, matches = length, []
            matches.append(prefix[previous + 1:previous + 1 + width])
    return matches if best >= minimum else []


class Serving:
    def __init__(self, engine, args, mode, eos, opportunity_log=None, tokenizer=None, gold=None, output=None, stops=()):
        self.engine, self.args, self.mode, self.eos = engine, args, mode, eos
        self.ar = mode == 'ar'
        self.pack = mode in PACK_POLICIES
        self.retain = self.pack and mode != 'pack'
        self.relax = mode in PACK_POLICIES[2:]
        self.tokenizer, self.gold, self.output = tokenizer, gold, output
        self.stops = frozenset(stops) | {eos}
        self.adaptive = bool(getattr(engine, 'exit_threshold', 0.))
        self.rcba = mode == 'fill_rcba' and args.sampler == 'S07'
        self.defer_depths = DEFER_MODES.get(mode, ())
        self.paired = args.paired_fill and not self.pack and args.sampler != 'G'
        self.proposal, self.check, self.correct = (
            torch.Generator(device='cuda').manual_seed(SEED + args.seed * 4 + index) for index in range(3))
        self.pass_s, self.arrivals, self.rejection = .02, 1., .25
        self.prefill_seconds = 0.
        self.prefill_batch_size = getattr(args, 'prefill_batch_size', 0)
        self.prefill_chunk_size = getattr(args, 'prefill_chunk_size', 0)
        self.opportunity_log = opportunity_log
        self.depth_ticks = Counter()
        self.replay = getattr(args, 'replay_tokens', {})
        self.fill_tree_nodes = getattr(args, 'fill_tree_nodes', NODE_BUDGET - 1)
        self.fill_branch_width = getattr(args, 'fill_branch_width', 2)
        self.profiler = None

    def record_opportunity(self, req, parent, reference, proposed, probs):
        event = measure(req, parent, reference, proposed, probs, self.engine.depth, self.mode, self.eos)
        event.update(model=self.args.model, sampler=self.args.sampler,
                     draft_depth=self.engine.draft_depth, seed=self.args.seed)
        self.opportunity_log.write(json.dumps(event) + '\n')

    def begin(self, req):
        if self.ar:
            return
        if not self.pack:
            self.query_suffix(req, req.root)
            self.trim_fill(req)
            return
        req.base = len(req.tokens)
        req.path, req.prob = [req.root], []
        req.limit = min(8, self.token_limit(req) - req.base)
        req.locked, req.checked, req.best = False, 0, 0
        req.mass, req.best_mass = 1., 1.
        if req.ident in self.replay:
            req.replay_masses = [req.mass]

    def protocol_stop(self, tokens):
        if not self.tokenizer or self.args.dataset != 'gsm8k':
            return False
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return bool(QUESTION_STOP.search(text) or FINAL_STOP.search(text))

    def detail(self, req):
        row = dict(id=req.ident, latency_s=req.times[-1] - req.start, ttft_s=req.times[0] - req.start,
                   confirmed_ids=req.tokens, confirmed_at_s=[ts - req.start for ts in req.times],
                   recovered_loops=req.recovered, corrections=req.corrected, rows=req.rows,
                   loops=req.work, mature_loops=req.mature_work, drafted=req.drafted, accepted=req.accepted,
                   epochs=req.epochs, edits=req.edits, eligible_edits=req.edit_trials,
                   edit_path_gain=req.edit_gain, retained_hits=req.retained_hits, retained_loops=req.retained_loops,
                   **req.row_breakdown())
        if self.adaptive:
            row['committed_depths'] = dict(req.committed_depths)
        if req.ident in self.replay or getattr(self.args, 'measure_from_offset', False):
            row['prompt_hash'] = blake2b(json.dumps(req.prompt).encode(), digest_size=16).hexdigest()
            row['prompt_tokens'] = len(req.prompt)
        if self.tokenizer:
            row['stop'] = req.finished or ('eos' if req.tokens[-1] in self.stops else 'cap')
            text = self.tokenizer.decode(req.tokens, skip_special_tokens=True)
            row['completion'] = QUESTION_STOP.split(text, maxsplit=1)[0] if self.args.dataset == 'gsm8k' else text
            if self.gold is not None:
                matches = FINAL_NUMBER.findall(row['completion'])
                answer = matches[-1].replace(',', '') if matches else None
                row.update(answer=answer, correct=answer is not None and Decimal(answer) == self.gold[req.ident])
        return row

    def publish(self, req, nodes):
        if self.tokenizer:
            tokens = list(req.tokens)
            for index, node in enumerate(nodes):
                tokens.append(node.token)
                reason = 'eos' if node.token in self.stops else 'protocol' if self.protocol_stop(tokens) else None
                if reason:
                    req.finished = reason
                    nodes = nodes[:index + 1]
                    break
        req.publish(nodes)
        if self.adaptive:
            req.committed_depths.update(node.parent.depth for node in nodes)

    def query_suffix(self, req, node):
        if node.token == self.eos or node.position >= len(req.prompt) + self.token_limit(req) - 1:
            return
        paths = suffixes(req.prefix(node), 64, 4)
        counts = Counter(tuple(path[:end]) for path in paths for end in range(1, len(path) + 1))
        slots = sorted(counts, key=lambda path: (-counts[path], len(path), path))[:4]
        ends = {(): node}
        for path in sorted(slots, key=len):
            parent = ends[path[:-1]]
            if parent.token != self.eos and parent.position < len(req.prompt) + self.token_limit(req) - 1:
                ends[path] = req.child(parent, path[-1], counts[path] / (counts.get(path[:-1], len(paths)) or 1) * (.7 if len(path) == 1 else 1))
            else:
                ends[path] = parent

    def trim_fill(self, req):
        pinned = {req.root}
        if req.blocked:
            pinned.update(req.blocked)
            for node in req.blocked:
                parent = node.parent
                while parent not in pinned:
                    pinned.add(parent)
                    parent = parent.parent
        ranking = sorted((node for node in req.all_nodes if node not in pinned),
                         key=lambda node: (-node.score, node.position))
        req.prune(pinned.union(ranking[:max(0, self.fill_tree_nodes + 1 - len(pinned))]))

    def defer_subtrees(self, req, ordered):
        blocked = set()
        for node in ordered[1:]:
            parent = node.parent
            if parent in blocked:
                blocked.add(node)
                continue
            if parent.preferred is None:
                continue
            for depth in reversed(self.defer_depths):
                preferred = parent.preferred.get(depth)
                if preferred is not None:
                    pause = node.depth >= depth and node.depth < self.engine.depth and node.token not in preferred
                    if pause:
                        blocked.add(node)
                        if not node.deferred:
                            req.defer_work['deferred_subtrees'] += 1
                    elif node.deferred:
                        req.defer_work['shallower_reactivations'] += 1
                    node.deferred = pause
                    break
        req.blocked = blocked

    def expand_fill(self, requests):
        jobs = [(req, node, depth) for req in requests for node in list(req.all_nodes)
                if node not in req.blocked and node.token != self.eos and node.position < len(req.prompt) + self.token_limit(req) - 1
                for depth in (1, 2) if depth in node.heads and depth not in node.updated]
        if jobs:
            scores = torch.stack([node.heads[depth] for _, node, depth in jobs]).float().softmax(1)
            weights, tokens = scores.topk(self.fill_branch_width)
            residual_ids = {}
            deeper = [(index, node) for index, (_, node, depth) in enumerate(jobs) if self.rcba and depth == 2]
            if deeper:
                proxy = torch.stack([node.heads[2] for _, node in deeper])
                shallow = torch.stack([node.heads[1] for _, node in deeper])
                delta = probability(proxy, 'S07') - probability(shallow, 'S07')
                fallback = scores[[index for index, _ in deeper]]
                ranked = torch.where(delta > 0, 1 + delta, fallback).topk(NODE_BUDGET + 2).indices.tolist()
                residual_ids.update((index, iter(ids)) for (index, _), ids in zip(deeper, ranked))
            added = defaultdict(list)
            for index, ((req, node, depth), values, path_weights) in enumerate(zip(jobs, tokens.tolist(), weights.tolist())):
                node.updated.add(depth)
                if self.defer_depths and 4 * depth in self.defer_depths:
                    if node.preferred is None:
                        node.preferred = {}
                    node.preferred[4 * depth] = tuple(values)
                occupied = node.children.keys()
                existing = set(occupied)
                for token, score in zip(values, path_weights):
                    if index in residual_ids and token not in existing:
                        ranked_token = next(candidate for candidate in residual_ids[index] if candidate not in occupied)
                        req.rcba_replacements += ranked_token != token
                        token = ranked_token
                    child = req.child(node, token, score)
                    child.score = max(child.score, node.score * score)
                    added[req].append(child)
            for req, children in added.items():
                self.trim_fill(req)
                for child in children:
                    if child in req.all_nodes and child not in req.blocked and child.score > 0:
                        self.query_suffix(req, child)
                self.trim_fill(req)

    def sample_target(self, ready):
        logits = torch.stack([req.root.heads[4] for req in ready])
        probs = None
        if self.args.sampler == 'G':
            selected = logits.argmax(-1)
            if self.opportunity_log:
                probs = probability(logits, 'G')
        else:
            probs = probability(logits, self.args.sampler)
            if self.paired:
                cdf = probs.cumsum(-1)
                uniforms = torch.stack([req.uniforms[len(req.tokens)] for req in ready])[:, None]
                quantiles = (uniforms * cdf[:, -1:]).clamp_max_(torch.nextafter(cdf[:, -1:], cdf[:, :1].new_zeros(())))
                selected = torch.searchsorted(cdf, quantiles, right=True).flatten()
            else:
                selected = draw(probs, self.correct).flatten()
        tokens = selected.tolist()
        if self.replay:
            tokens = [self.replay[req.ident][len(req.tokens)] if req.ident in self.replay else token
                      for req, token in zip(ready, tokens)]
        return tokens, probs

    def advance_ar(self, requests):
        ready = [req for req in requests if 4 in req.root.heads]
        if ready:
            tokens, _ = self.sample_target(ready)
            for req, token in zip(ready, tokens):
                node = req.child(req.root, token)
                self.publish(req, [node])
                if not self.done(req):
                    req.rebase(node, {node})

    def advance_fill(self, requests):
        self.expand_fill(requests)
        ready = [req for req in requests if 4 in req.root.heads]
        while ready:
            tokens, probs = self.sample_target(ready)
            more = []
            for index, (req, token) in enumerate(zip(ready, tokens)):
                if self.opportunity_log:
                    self.record_opportunity(req, req.root, token, None, probs[index])
                if req.resume_since is not None:
                    req.defer_work['resume_wait_s'] += perf_counter() - req.resume_since
                    req.defer_work['resume_completed'] += 1
                    req.resume_since = None
                node = req.child(req.root, token)
                req.recovered += node.depth
                req.corrected += int(node.depth == 0)
                self.publish(req, [node])
                frozen = node in req.blocked
                if frozen:
                    req.defer_work['deferred_hits'] += 1
                if not self.done(req):
                    if frozen:
                        req.defer_work['resumes'] += 1
                        req.defer_work['resumed_from_depth'] += node.depth
                        req.defer_work['resume_remaining_loops'] += self.engine.depth - node.depth
                        req.resume_since = req.times[-1]
                        node.deferred = False
                        req.blocked.discard(node)
                    req.rebase(node, set(req.subtree(node)))
                    self.query_suffix(req, node)
                    self.trim_fill(req)
                    if 4 in node.heads:
                        more.append(req)
            ready = more

    def token_limit(self, req):
        replay = self.replay.get(req.ident)
        if replay is not None:
            return len(replay)
        return min(req.generation_limit or self.args.tokens, self.args.tokens)

    def done(self, req):
        return bool(req.tokens) and (req.finished or len(req.tokens) >= self.token_limit(req) or req.tokens[-1] in self.stops)

    def add_edge(self, req, node, proposal):
        req.path.append(node)
        req.prob.append(proposal)
        req.drafted += 1
        req.locked = len(req.prob) == req.limit or node.token in self.stops

    def advance_draft(self, requests):
        jobs = [(req, req.path[-1]) for req in requests if not req.locked and 1 in req.path[-1].heads]
        if not jobs:
            return
        proposals = probability(torch.stack([node.heads[1] for _, node in jobs]), self.args.sampler)
        tokens = draw(proposals, self.proposal).flatten().tolist()
        width = 3 if self.args.concurrent >= 8 else 8
        for (req, node), proposal, token in zip(jobs, proposals.unbind(), tokens):
            child = req.child(node, token)
            self.add_edge(req, child, proposal)
            if not req.locked:
                matches = suffixes(req.prefix(child), 4, width - 1)
                if matches:
                    for copied in matches[0]:
                        child = req.child(child, copied)
                        self.add_edge(req, child, copied)
                        if req.locked:
                            break

    def dense(self, proposals, exact):
        mixed = exact.new_zeros(exact.shape)
        dense = [(index, proposal) for index, proposal in enumerate(proposals) if isinstance(proposal, torch.Tensor)]
        copied = [(index, proposal) for index, proposal in enumerate(proposals) if isinstance(proposal, int)]
        if dense:
            mixed.index_copy_(0, torch.tensor([index for index, _ in dense], device='cuda'),
                              torch.stack([proposal for _, proposal in dense]))
        if copied:
            mixed[tuple(torch.tensor(component, device='cuda') for component in zip(*copied))] = 1.
        return mixed

    def replacement(self, req, parent, reference, exact):
        if not parent.children or reference in self.stops:
            return reference
        tokens = [token for token in parent.children if token != reference and token not in self.stops]
        if not tokens:
            return reference
        scores = torch.cat((exact[[reference, *tokens]], exact.max().reshape(1))).tolist()
        original, peak = scores[0], scores[-1]
        current = parent.children.get(reference)
        baseline = readiness(current, self.engine.depth, self.eos) if current else 0
        choices = []
        for token, probability in zip(tokens, scores[1:-1]):
            if probability <= 0 or probability < self.args.min_support * peak:
                continue
            node = parent.children[token]
            gain = readiness(node, self.engine.depth, self.eos) - baseline
            if gain <= 0:
                continue
            regret = max(0., math.log(original / probability)) if original else 0.
            if self.mode == 'pack_value':
                priority = gain / (.1 + regret)
            elif self.mode == 'pack_suffix':
                length = max(item.position - node.position + 1 for item in req.subtree(node))
                previous = max((item.position - current.position + 1 for item in req.subtree(current)), default=0) if current else 0
                priority = max(0, length - previous) / (.1 + regret)
            else:
                priority = probability
            choices.append((priority, probability, token, gain))
        if not choices or self.protocol_stop(req.tokens + [reference]):
            return reference
        req.edit_trials += 1
        priority, _, token, gain = max(choices)
        if priority < self.args.priority_floor:
            return reference
        if self.args.edit_rate < 1:
            key = f'{self.args.seed}/{req.ident}/{len(req.tokens)}'
            chance = int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), 'big') / (1 << 64)
            if chance >= self.args.edit_rate:
                return reference
        req.edits += 1
        req.edit_gain += gain
        return token

    def verify(self, requests):
        leaf_ready = []
        while True:
            jobs = [req for req in requests if req.checked < len(req.prob) and 4 in req.path[req.checked].heads]
            if not jobs:
                break
            exact = probability(torch.stack([req.path[req.checked].heads[4] for req in jobs]), self.args.sampler)
            proposal = self.dense([req.prob[req.checked] for req in jobs], exact)
            mass = exact.new_tensor([req.mass for req in jobs])
            delta = exact * mass[:, None] - proposal
            outside = (-delta).clamp_min_(0).sum(1)
            stop = torch.where(outside > 0, delta.clamp_min_(0).sum(1) / outside, mass).clamp_(0, 1)
            accept = torch.rand(len(jobs), device='cuda', generator=self.check) < stop
            selected = torch.tensor([[req.path[req.checked + 1].token] for req in jobs], device='cuda')
            next_mass = ((exact.gather(1, selected) / proposal.gather(1, selected)).flatten() * mass).clamp_max_(1.)
            for req, (passed, updated) in zip(jobs, torch.stack((accept, next_mass), 1).tolist()):
                if passed and req.checked:
                    req.best, req.best_mass = req.checked, req.mass
                req.mass = updated
                req.checked += 1
                if req.ident in self.replay:
                    req.replay_masses.append(updated)
        for req in requests:
            if not req.locked or req.checked != len(req.prob):
                continue
            leaf = req.path[-1]
            terminal = leaf.token in self.stops or len(req.prob) == self.token_limit(req) - req.base
            if terminal or 4 in leaf.heads:
                leaf_ready.append(req)
        if not leaf_ready:
            return
        uniforms = torch.rand(len(leaf_ready), device='cuda', generator=self.check).tolist()
        residuals, close = [], []
        for req, uniform in zip(leaf_ready, uniforms):
            if uniform < req.mass:
                req.best, req.best_mass = len(req.prob), req.mass
            if req.ident in self.replay:
                reference = self.replay[req.ident]
                req.best = 0
                for node, token in zip(req.path[1:], reference[req.base:req.base + len(req.prob)]):
                    if node.token != token:
                        break
                    req.best += 1
                req.best_mass = req.replay_masses[req.best]
            req.accepted += req.best
            req.epochs += 1
            self.rejection = .95 * self.rejection + .05 * (req.best < len(req.prob))
            self.publish(req, req.path[1:req.best + 1])
            if not self.done(req):
                close.append(req)
                residuals.append(req.best < len(req.prob))
        if not close:
            return
        exact = probability(torch.stack([req.path[req.best].heads[4] for req in close]), self.args.sampler)
        proposal = self.dense([req.prob[req.best] if correct else 0 for req, correct in zip(close, residuals)], exact)
        mass = exact.new_tensor([req.best_mass for req in close])
        correction = (exact * mass[:, None] - proposal).clamp_min_(0)
        policy = torch.where(torch.tensor(residuals, device='cuda')[:, None], correction, exact)
        for index, (req, token, correct) in enumerate(zip(close, draw(policy, self.correct).flatten().tolist(), residuals)):
            parent = req.path[req.best]
            if self.opportunity_log and correct:
                self.record_opportunity(req, parent, token, req.path[req.best + 1].token, exact[index])
            if self.relax and correct:
                token = self.replacement(req, parent, token, exact[index])
            if req.ident in self.replay:
                token = self.replay[req.ident][len(req.tokens)]
            node = req.child(parent, token)
            req.corrected += correct
            req.recovered += node.depth if correct else 0
            self.publish(req, [node])
            if not self.done(req):
                req.rebase(node, set(req.subtree(node)) if self.retain else {node})
                self.begin(req)

    def rows(self, requests):
        by_plane = [[] for _ in range(self.engine.depth)]
        queues = []
        for req in requests:
            if self.retain and len(req.all_nodes) > NODE_BUDGET:
                keep = set(req.path)
                for node in sorted(req.all_nodes, key=lambda node: (node.position, -node.depth)):
                    if len(keep) == NODE_BUDGET:
                        break
                    if node.parent in keep:
                        keep.add(node)
                req.prune(keep)
            ordered = list(req.subtree(req.root))
            if self.defer_depths:
                self.defer_subtrees(req, ordered)
            for index, node in enumerate(ordered):
                node.order = index
                req.allocate(node)
            for node in reversed(ordered):
                node.end = max((child.end for child in node.children.values()), default=node.order + 1)
            queues.append((req, ordered))
        if self.pack:
            gate = self.engine.draft_depth
            mean_backlog = sum(sum(node.depth == gate for node in nodes) for _, nodes in queues) / len(queues)
            history = sum(len(req.history) for req, _ in queues)
            row_s = history * self.engine.kv_bytes_per_cell / 850e9
            rho = row_s / self.pass_s
            threshold = min(8, math.sqrt(2 * self.arrivals * rho / max(.05, self.rejection)))
        else:
            threshold = 0.
        for req, ordered in queues:
            active = set(req.path) if self.retain else None
            row_nodes = [node for node in ordered if node in active] if active is not None else ordered
            mask = 0
            for depth in range(self.engine.depth):
                if (self.pack and depth == self.engine.draft_depth and not req.locked and mean_backlog < threshold
                        and 4 not in req.path[-1].heads):
                    continue
                selected, ready = [], set()
                cap = (3 if self.args.concurrent >= 8 else 8) if self.pack and depth == 0 else 8
                for node in row_nodes:
                    if (node not in req.blocked and not node.core_done and node.depth == depth and
                            (node.parent is None or node.parent.depth > depth or node.parent in ready or node.parent.core_done)):
                        selected.append(node)
                        ready.add(node)
                        if len(selected) == cap:
                            break
                if selected:
                    mask |= 1 << depth
                    if self.adaptive:
                        history = [(slot, -1, len(ordered), req.history_planes.get(slot, depth)) for slot in req.history[:-1]]
                        history.extend((node.slot, node.order, node.end, node.depth - 1 if node.core_done else depth)
                                       for node in row_nodes if node.depth > depth or node in ready or node.core_done)
                    else:
                        history = [(slot, -1, len(ordered)) for slot in req.history[:-1]]
                        history.extend((node.slot, node.order, node.end) for node in row_nodes if node.depth > depth or node in ready)
                    by_plane[depth].append((selected, history))
                    req.count_row(selected)
            if mask and getattr(self.args, 'depth_trace', None):
                self.depth_ticks[mask] += 1
        shallow = sum(len(group) for group, _ in by_plane[0]) / len(requests)
        self.arrivals = .9 * self.arrivals + .1 * shallow
        return [row for plane in by_plane for row in plane]

    def run(self, entries):
        requests, completed, details = [], [], []
        pending = deque()
        prefill = None
        advances = peak_decode_batch = overlap_turns = 0
        startup = self.prefill_chunk_size and self.args.prefill_startup_batch
        cohort_only = getattr(self.args, 'prefill_cohort_only', False)
        prefill_spans = []
        entries = deque(enumerate(entries))
        online = bool(entries and 'arrival_s' in entries[0][1])
        ar_stride = getattr(self.args, 'ar_stride', 0)
        if self.paired:
            uniforms = torch.rand((self.args.requests, self.args.tokens), generator=self.correct, device='cuda')
        available = list(range(self.args.concurrent))
        start = perf_counter()
        prompt_capacity = getattr(getattr(self.engine, 'compact', None), 'prompt_capacity', 0)
        free = list(range(prompt_capacity, self.engine.capacity))
        if ar_stride:
            free.reverse()
        prompt_free = list(range(prompt_capacity)) if prompt_capacity else None
        while requests or entries or pending:
            fresh = []
            arrival = perf_counter()
            if not cohort_only or (not requests and not pending):
                while available and entries:
                    example, entry = entries[0]
                    due = start + entry['arrival_s'] if online else arrival
                    if due > arrival:
                        break
                    entries.popleft()
                    index = available.pop(0)
                    base = index * ar_stride
                    slots = list(range(base + ar_stride - 1, base - 1, -1)) if ar_stride else free
                    req = Request(entry, slots, due, prompt_free)
                    req.slot_base = base
                    if self.paired:
                        req.uniforms = uniforms[example]
                    req.index = index
                    fresh.append(req)
            if cohort_only and fresh:
                startup = True
            if self.prefill_chunk_size:
                pending.extend(fresh)
                if pending:
                    torch.cuda.synchronize()
                    prefill_start = perf_counter()
                    if prefill is None:
                        prefill = self.engine.prefill_chunks(pending[0], self.prefill_chunk_size)
                    overlap_turns += bool(requests) and not startup
                    with stage(self.profiler, 'prefill'):
                        for _ in range(self.args.prefill_chunks_per_turn):
                            if next(prefill, False) is False:
                                req = pending.popleft()
                                prefill = None
                                self.begin(req)
                                requests.append(req)
                                break
                        torch.cuda.synchronize()
                    prefill_end = perf_counter()
                    self.prefill_seconds += prefill_end - prefill_start
                    if self.replay:
                        prefill_spans.append((prefill_start, prefill_end))
                if startup and not pending:
                    startup = False
                if startup or (pending and not requests):
                    continue
            elif fresh:
                prefill_start = perf_counter()
                with stage(self.profiler, 'prefill'):
                    batch_size = self.prefill_batch_size or len(fresh)
                    for start_index in range(0, len(fresh), batch_size):
                        self.engine.prefill(fresh[start_index:start_index + batch_size], self.eos)
                    torch.cuda.synchronize()
                prefill_end = perf_counter()
                self.prefill_seconds += prefill_end - prefill_start
                if self.replay:
                    prefill_spans.append((prefill_start, prefill_end))
                for req in fresh:
                    self.begin(req)
                requests.extend(fresh)
            if not requests:
                if entries:
                    sleep(max(0., start + entries[0][1].get('arrival_s', 0.) - perf_counter()))
                    continue
                break
            peak_decode_batch = max(peak_decode_batch, len(requests))
            pass_start = perf_counter()
            with stage(self.profiler, 'scheduler/decide'):
                if self.ar:
                    self.advance_ar(requests)
                elif not self.pack:
                    self.advance_fill(requests)
                else:
                    self.advance_draft(requests)
                    self.verify(requests)
            alive = []
            for req in requests:
                if self.done(req):
                    if req.ident in self.replay and req.tokens != self.replay[req.ident]:
                        raise ValueError(f'Replay token mismatch for {req.ident} at length {len(req.tokens)}')
                    detail = self.detail(req)
                    details.append(detail)
                    if self.output:
                        self.output.write(json.dumps(dict(method=self.mode, **detail)) + '\n')
                        self.output.flush()
                    req.release()
                    req.initial = None
                    completed.append(req)
                    available.append(req.index)
                else:
                    alive.append(req)
            requests = alive
            if requests and self.ar:
                with stage(self.profiler, 'model/advance'):
                    self.engine.advance_ar(requests)
                advances += 1
            elif requests:
                with stage(self.profiler, 'scheduler/rows'):
                    rows = self.rows(requests)
                if rows or self.adaptive:
                    with stage(self.profiler, 'model/advance'):
                        self.engine.advance(rows, requests)
                    advances += bool(rows)
            self.pass_s = .95 * self.pass_s + .05 * (perf_counter() - pass_start)
            if self.profiler:
                self.profiler.step()
        elapsed = completed[-1].times[-1] - start
        timings = getattr(self.args, 'replay_timings', None)
        if timings is not None and self.replay:
            timings.write_text(json.dumps({
                'prefill_spans_s': [[begin - start, end - start] for begin, end in prefill_spans],
                'request_start_s': {req.ident: req.start - start for req in completed},
            }) + '\n')
        total = sum(len(req.tokens) for req in completed)
        latency = [req.times[-1] - req.start for req in completed]
        ttft = [req.times[0] - req.start for req in completed]
        tpot = [(req.times[-1] - req.times[0]) / (len(req.times) - 1) for req in completed if len(req.times) > 1]
        work = Counter()
        for req in details:
            work.update({key: req[key] for key in (*ROW_TYPES, 'useful_native_cells', 'rejected_native_cells',
                                                   'rejected_cells_d9_32', 'rcba_replacements', 'coda_rows',
                                                   'epochs', *DEFER_COUNTERS)})
        row_count = sum(req.rows for req in completed)
        cells = sum(req.work for req in completed)
        drafted = sum(req.drafted for req in completed)
        return dict(method=self.mode, dataset=self.args.dataset, sampler=self.args.sampler, concurrent=self.args.concurrent,
                    max_tokens=self.args.tokens, seed=self.args.seed, requests=len(completed), confirmed=total,
                    elapsed_s=elapsed, prefill_s=self.prefill_seconds,
                    e2e_confirmed_tokens_s=total / elapsed,
                    decode_confirmed_tokens_s=total / (elapsed - self.prefill_seconds),
                    p99_request_ms=1000 * np.quantile(latency, .99), p99_ttft_ms=1000 * np.quantile(ttft, .99),
                    p99_tpot_ms=1000 * np.quantile(tpot, .99) if tpot else None,
                    mean_request_s=float(np.mean(latency)), peak_decode_batch=peak_decode_batch,
                    overlapped_prefill_turns=overlap_turns, correct=sum(row.get('correct', False) for row in details) if self.gold is not None else None,
                    truncated=sum(row.get('stop') == 'cap' for row in details) if self.tokenizer else None,
                    edits=sum(req.edits for req in completed), eligible_edits=sum(req.edit_trials for req in completed),
                    edit_path_gain=sum(req.edit_gain for req in completed),
                    retained_hits=sum(req.retained_hits for req in completed), retained_loops=sum(req.retained_loops for req in completed),
                    engine_advances=advances, peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                    recovered_loops=sum(req.recovered for req in completed),
                    corrections=sum(req.corrected for req in completed), drafted=drafted,
                    accepted=sum(req.accepted for req in completed), rows=row_count, recurrent_cells=cells,
                    mature_cells=sum(req.mature_work for req in completed),
                    mean_row_width=cells / row_count if row_count else 0.,
                    useful_native_cells_per_row=work['useful_native_cells'] / row_count if row_count else 0.,
                    mean_drafted_length=drafted / work['epochs'] if work['epochs'] else None, **work), details


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('ouro', 'huginn'), default='ouro')
    parser.add_argument('--dataset', choices=('gsm8k', 'math500', 'humanevalplus'), default='gsm8k')
    parser.add_argument('--sampler', choices=('G', 'S07', 'S10'), default='S07')
    parser.add_argument('--concurrent', type=int, default=1)
    parser.add_argument('--prefill-batch-size', type=int, default=0)
    parser.add_argument('--prefill-chunk-size', type=int, default=0)
    parser.add_argument('--prefill-chunks-per-turn', type=int, default=8)
    parser.add_argument('--prefill-startup-batch', action='store_true')
    parser.add_argument('--prefill-cohort-only', action='store_true')
    parser.add_argument('--requests', type=int, default=8)
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--offset', type=int, default=50)
    parser.add_argument('--measure-from-offset', action='store_true')
    parser.add_argument('--paired-fill', action='store_true')
    parser.add_argument('--opportunity-log', type=Path)
    parser.add_argument('--depth-trace', type=Path)
    parser.add_argument('--pack-draft-depth', type=int, choices=(2, 4, 8), default=8)
    parser.add_argument('--fill-draft-depth', type=int, choices=(2, 4))
    parser.add_argument('--fill-tree-nodes', type=int, choices=range(1, NODE_BUDGET), default=NODE_BUDGET - 1)
    parser.add_argument('--fill-branch-width', type=int, choices=(1, 2), default=2)
    parser.add_argument('--time-rowpack', action='store_true')
    parser.add_argument('--huginn-target-depth', type=int, choices=(12, 16, 32, 64), default=32)
    parser.add_argument('--huginn-group-ends', type=int, nargs='+')
    parser.add_argument('--huginn-exit-threshold', type=float, default=0.)
    parser.add_argument('--huginn-extend-rope', action='store_true')
    parser.add_argument('--planefuse', choices=('mapped', 'fused', 'compact', 'dp2-protected'))
    parser.add_argument('--planefuse-no-row-fusion', action='store_true')
    parser.add_argument('--quality', action='store_true')
    parser.add_argument('--min-support', type=float, default=.2)
    parser.add_argument('--edit-rate', type=float, default=1.)
    parser.add_argument('--priority-floor', type=float, default=0.)
    parser.add_argument('--gsm8k-cot', type=Path)
    parser.add_argument('--synthetic-context', type=int, default=0)
    parser.add_argument('--replay-continuations', type=Path)
    parser.add_argument('--profile-stages', action='store_true')
    parser.add_argument('--profile-early', action='store_true')
    parser.add_argument('--methods', nargs='+', choices=MODES)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.prefill_batch_size < 0:
        parser.error('--prefill-batch-size must be nonnegative (0 keeps the default)')
    if args.prefill_chunk_size < 0 or args.prefill_chunks_per_turn < 1:
        parser.error('prefill chunk size must be nonnegative and chunks per turn must be positive')
    if args.huginn_extend_rope and (args.model != 'huginn' or not args.synthetic_context):
        parser.error('RoPE extension requires Huginn and --synthetic-context')
    args.methods = args.methods or (('pack', 'fill', 'fill_mature') if args.model == 'huginn' else ('fill', 'fill_rcba'))
    if (args.fill_draft_depth or args.fill_tree_nodes != NODE_BUDGET - 1 or args.fill_branch_width != 2) and (
            args.model != 'huginn' or tuple(args.methods) != ('fill',)):
        parser.error('tree ablations require --model huginn --methods fill')
    if args.time_rowpack and args.model != 'huginn':
        parser.error('--time-rowpack requires Huginn')
    if args.planefuse and (args.huginn_exit_threshold or any(mode not in ('pack', 'fill') for mode in args.methods)):
        parser.error('--planefuse requires full-depth pack or fill')
    if args.planefuse == 'compact' and args.model != 'huginn':
        parser.error('compact storage is currently supported for Huginn')
    if args.planefuse_no_row_fusion and args.planefuse != 'compact':
        parser.error('--planefuse-no-row-fusion requires --planefuse compact')
    if args.huginn_group_ends and (args.model != 'huginn' or args.planefuse != 'compact'
                                   or args.huginn_group_ends[0] < 1
                                   or args.huginn_group_ends[-1] != args.huginn_target_depth
                                   or args.huginn_group_ends != sorted(set(args.huginn_group_ends))):
        parser.error('--huginn-group-ends requires compact Huginn and increasing endpoints ending at target depth')
    if args.planefuse == 'dp2-protected' and args.model != 'ouro':
        parser.error('--planefuse dp2-protected requires Ouro')
    if 'ar' in args.methods and (args.methods != ['ar'] or args.model != 'huginn' or args.concurrent != 1
                                 or args.planefuse or args.huginn_exit_threshold or args.opportunity_log):
        parser.error('ar requires a standalone, full-depth, native Huginn run at concurrency 1')
    if args.replay_continuations and tuple(args.methods) not in (('fill',), ('pack',), ('ar',)):
        parser.error('--replay-continuations requires one method: fill, pack or ar')
    if args.prefill_cohort_only and not args.prefill_chunk_size:
        parser.error('--prefill-cohort-only requires chunked prefill')
    if args.profile_stages and args.model != 'huginn':
        parser.error('--profile-stages requires Huginn')
    if args.huginn_exit_threshold and (args.model != 'huginn' or 'fill_mature' in args.methods):
        parser.error('latent convergence requires Huginn without mature drafting')
    model_id = str(Path('models', args.model).absolute())
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    options = {'attn_implementation': 'sdpa'} if args.model == 'ouro' else {}
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                device_map={'': 'cuda:0'}, **options).eval()
    entries = prompts(args.dataset, args.offset + args.requests + 1, tokenizer)
    gold = None
    stops = ()
    if args.quality:
        if args.dataset == 'gsm8k':
            gold = {f'test/{index}': Decimal(json.loads(line)['answer'].rsplit('####', 1)[1].strip().replace(',', ''))
                    for index, line in enumerate(Path('data/gsm8k.jsonl').read_text().splitlines())}
        configured = model.generation_config.eos_token_id
        stops = tuple(configured) if isinstance(configured, list) else () if configured is None else (configured,)
    if args.gsm8k_cot:
        from huginn_sparse_ar import chat_examples

        if args.dataset != 'gsm8k':
            parser.error('--gsm8k-cot is only supported on GSM8K')
        chat_examples(tokenizer, args.gsm8k_cot, entries[args.offset:])
    if args.measure_from_offset:
        warm = dict(entries[args.offset], id=f'{entries[args.offset]["id"]}/warmup')
        entries = entries[args.offset:args.offset + args.requests]
        if len(entries) != args.requests:
            parser.error('requested range extends beyond the dataset')
    else:
        warm, *entries = entries[args.offset:]
    if args.replay_continuations:
        rows = list(map(json.loads, args.replay_continuations.read_text().splitlines()))
        if any(row.get('method') == 'fill' for row in rows):
            rows = [row for row in rows if row.get('method') == 'fill']
        args.replay_tokens = {row['id']: row['confirmed_ids'] for row in rows}
        if len(args.replay_tokens) != len(rows):
            parser.error('replay must contain one reference per request ID')
        if any(not 0 < len(args.replay_tokens.get(entry['id'], ())) <= args.tokens for entry in entries):
            parser.error('replay must cover every measured request within the token budget')
        args.replay_timings = args.out.with_suffix('.timing.json')
    if args.synthetic_context:
        context = args.synthetic_context
        if args.model == 'huginn':
            rope_length = model.freqs_cis.size(1)
            if args.huginn_extend_rope and context + args.tokens > rope_length:
                precompute = importlib.import_module(type(model).__module__).precompute_freqs_cis
                extended = precompute(model.config.head_dim, context + args.tokens, model.config.rope_base)
                model.freqs_cis = torch.cat((model.freqs_cis, extended[:, rope_length:].to(model.freqs_cis)), dim=1)
            context = min(context, model.freqs_cis.size(1) - args.tokens)
        filler = tokenizer.encode('Background: This paragraph contains no information needed for the following problem.\n',
                                  add_special_tokens=False)
        for entry in [warm, *entries]:
            tokens = entry['token_ids']
            extra = max(0, context - len(tokens))
            prefix = (filler * math.ceil(extra / len(filler)))[:extra]
            start = int(tokens[0] == tokenizer.bos_token_id)
            entry['token_ids'] = tokens[:start] + prefix + tokens[start:]
    length = max(len(entry['token_ids']) for entry in [warm, *entries]) + args.tokens
    largest_prompts = sorted((len(entry['token_ids']) for entry in [warm, *entries]), reverse=True)[:args.concurrent]
    autoregressive = args.methods == ['ar']
    slots = sum(largest_prompts) + args.concurrent * (args.tokens + (0 if autoregressive else NODE_BUDGET))
    if args.model == 'huginn':
        from huginn_rows import HuginnRows

        engine = HuginnRows(model, slots, [warm, *entries], length, args.seed,
                            args.huginn_target_depth, args.huginn_exit_threshold,
                            2 * NODE_BUDGET * args.concurrent if args.planefuse == 'compact' else 0,
                            args.huginn_group_ends, autoregressive=autoregressive)
        engine.fuse_recurrent_rows = not args.planefuse_no_row_fusion
    else:
        engine = OuroRows(model, slots, sum(largest_prompts),
                          2 * NODE_BUDGET * args.concurrent if args.planefuse == 'dp2-protected' else 0)
    engine.planefuse = args.planefuse
    print(f'model ready: {args.model=} {args.concurrent=} {slots=} {args.dataset=} {args.sampler=}', flush=True)
    warm_run = argparse.Namespace(**(vars(args) | {'tokens': 4, 'concurrent': 1, 'replay_tokens': {}}))
    warm_mode = 'ar' if autoregressive else 'fill'
    if args.model == 'huginn':
        engine.configure(warm_mode, fill_draft_depth=args.fill_draft_depth)
    Serving(engine, warm_run, warm_mode, tokenizer.eos_token_id).run([warm])
    print('warmup complete', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.opportunity_log:
        args.opportunity_log.parent.mkdir(parents=True, exist_ok=True)
    events = args.opportunity_log.open('w', buffering=1) if args.opportunity_log else nullcontext(None)
    with args.out.open('w') as handle, args.out.with_suffix('.jsonl').open('w') as trace, events as opportunities:
        for mode in args.methods:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            engine.core_rows = 0
            print(f'begin {mode}', flush=True)
            if args.model == 'huginn':
                engine.configure('pack' if mode in PACK_POLICIES else mode, args.concurrent, args.pack_draft_depth,
                                 args.fill_draft_depth)
                engine.time_rowpack, engine.rowpack_seconds = args.time_rowpack, 0.
                engine.rowpack_timing = RowPackTiming() if args.time_rowpack else None
            serving = Serving(engine, args, mode, tokenizer.eos_token_id, opportunities,
                              tokenizer if args.quality else None, gold, trace, stops)
            profile = PhaseProfile(early=args.profile_early) if args.profile_stages else None
            engine.profile_stages = args.profile_stages
            with profile.profiler if profile else nullcontext() as serving.profiler:
                row, _ = serving.run(entries)
            if profile:
                profile.save(args.out.with_suffix(f'.{mode}.profile.json'), row)
            if args.depth_trace:
                with args.depth_trace.open('a') as depth_trace:
                    depth_trace.write(json.dumps(dict(model=args.model, mode=mode, counts=serving.depth_ticks)) + '\n')
            row['model'] = args.model
            row['draft_depth'] = engine.draft_depth
            if args.time_rowpack:
                engine.rowpack_timing.save(args.out.with_suffix(f'.{mode}.rowpack.json'))
                row.update(draft_depths='+'.join(map(str, engine.draft_depths)), fill_tree_nodes=args.fill_tree_nodes,
                           fill_branch_width=args.fill_branch_width, core_rowpack_s=engine.rowpack_seconds)
            row['target_depth'] = engine.depth
            row['kv_layout'] = args.planefuse or 'native'
            if args.planefuse == 'compact':
                row['cross_depth_row_fusion'] = engine.fuse_recurrent_rows
            if args.huginn_group_ends:
                row['huginn_group_ends'] = ':'.join(map(str, args.huginn_group_ends))
            row['physical_core_rows'] = engine.core_rows
            row['synthetic_context'] = args.synthetic_context
            if args.huginn_extend_rope:
                row.update(rope_original_length=rope_length, rope_effective_length=model.freqs_cis.size(1))
            if args.prefill_batch_size or args.prefill_chunk_size:
                row.update(prefill_batch_size=args.prefill_batch_size, prefill_chunk_size=args.prefill_chunk_size,
                           prefill_chunks_per_turn=args.prefill_chunks_per_turn, prefill_startup_batch=args.prefill_startup_batch,
                           prefill_cohort_only=args.prefill_cohort_only,
                           requests_per_min=60 * row['requests'] / row['elapsed_s'],
                           peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9)
            row['max_prompt_tokens'] = length - args.tokens
            row['replay'] = bool(args.replay_continuations)
            row['exit_threshold'] = args.huginn_exit_threshold
            row['min_support'] = args.min_support
            row['priority_floor'] = args.priority_floor
            row['edit_rate'] = args.edit_rate
            row['gpu'] = torch.cuda.get_device_name()
            row['gpu_index'] = os.environ.get('CUDA_VISIBLE_DEVICES', '')
            writer = csv.DictWriter(handle, fieldnames=row)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(row, flush=True)


if __name__ == '__main__':
    main()
