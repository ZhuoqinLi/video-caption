import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def readiness(node, depth, eos):
    if 4 in node.heads:
        if node.token != eos and node.children:
            return node.depth + max(readiness(child, depth, eos) for child in node.children.values())
        return node.depth
    return node.depth


def measure(request, parent, reference, proposed, probabilities, depth, mode, eos):
    tokens = sorted(set(parent.children) | {reference})
    scores = probabilities[tokens].tolist()
    peak = probabilities.max().item()
    candidates = []
    for token, probability in zip(tokens, scores):
        child = parent.children.get(token)
        current = child.depth if child else 0
        path = readiness(child, depth, eos) if child else 0
        candidates.append(dict(token=token, probability=probability, reused_depth=current,
                               next_readout_loops=(depth - current) if token != eos else 0,
                               path_progress=path, subtree_cells=sum(node.depth for node in request.subtree(child)) if child else 0,
                               terminal=token == eos))
    return dict(task=request.ident, position=parent.position - len(request.prompt) + 1, mode=mode,
                target_depth=depth, reference=reference, proposed=proposed, peak=peak,
                reference_terminal=reference == eos, candidates=candidates)


def opportunities(event, ratio, metric, cost_floor):
    if event['reference_terminal']:
        return []
    reference = next(item for item in event['candidates'] if item['token'] == event['reference'])
    choices = []
    for item in event['candidates']:
        probability = item['probability']
        if item['terminal'] or item['token'] == event['reference'] or not probability or probability < ratio * event['peak']:
            continue
        gain = item[metric] - reference[metric]
        if gain <= 0:
            continue
        regret = max(0., math.log(reference['probability'] / probability)) if reference['probability'] else 0.
        choices.append((gain, probability, gain / (cost_floor + regret)))
    return choices


def curve(events, ratio, metric, cost_floor):
    options = [choices for event in events if (choices := opportunities(event, ratio, metric, cost_floor))]
    strategies = ('value', 'probability', 'value_per_regret')
    ceiling = sum(max(choices)[0] for choices in options)
    for index, strategy in enumerate(strategies):
        order = sorted((max(choices, key=lambda choice: choice[index]) for choices in options),
                       key=lambda choice: choice[index], reverse=True)
        for fraction in (.05, .1, .2, .5, 1.):
            count = math.ceil(len(options) * fraction)
            gain = sum(choice[0] for choice in order[:count])
            yield dict(metric=metric, strategy=strategy, fraction=fraction, events=len(events), eligible=len(options),
                       changed=count, gained=gain, ceiling=ceiling, fraction_of_ceiling=gain / ceiling if ceiling else 0.)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('traces', type=Path, nargs='+')
    cli.add_argument('--ratio', type=float, default=.2)
    cli.add_argument('--cost-floor', type=float, default=.1)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    groups = defaultdict(list)
    for path in args.traces:
        with path.open() as source:
            for row in map(json.loads, source):
                groups[row['model'], row['mode'], row['draft_depth'], row['target_depth']].append(row)
    rows = []
    for (model, mode, draft, target), events in groups.items():
        for metric in ('reused_depth', 'path_progress'):
            for result in curve(events, args.ratio, metric, args.cost_floor):
                rows.append(dict(model=model, mode=mode, draft_depth=draft, target_depth=target, ratio=args.ratio, **result))
    if not rows:
        raise SystemExit('No verification events found')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w') as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
