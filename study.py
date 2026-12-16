from itertools import combinations
from pathlib import Path
import csv
import numpy as np

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
SEED = 261215
ANT = 4
USERS = 12


def network(drop, height, aerial, count=32):
    rng = np.random.default_rng([SEED, drop, count])
    pos = np.column_stack((rng.uniform(0, 500, (count, 2)), np.full(count, 10.0)))
    if aerial:
        pos[-aerial:, 2] = height
    users = np.column_stack((rng.uniform(0, 500, (USERS, 2)), np.full(USERS, 1.5)))
    dist = np.linalg.norm(users[:, None] - pos, axis=2)
    exponent = np.where(pos[:, 2] > 10, 2.4, 3.5)
    gain = 10 ** ((30 + rng.normal(0, 4, dist.shape)) / 10) * (dist / 10) ** -exponent
    return pos, dist, gain


def choose(pos, dist, gain, budget):
    count = len(pos)
    yield 'Near', dist.argsort()[:, :budget]
    yield 'Power', (-gain).argsort()[:, :budget]
    costs = gain * (1 + gain.sum(axis=0))
    rows = np.arange(USERS)
    quality = gain / (1 + gain.sum(axis=0))
    yield 'Ratio', (-quality).argsort()[:, :budget]
    selected = np.empty((USERS, budget), dtype=int)
    mask = np.zeros_like(gain, dtype=bool)
    signal = np.zeros((USERS, 1))
    denom = np.zeros_like(signal)
    for step in range(budget):
        score = (signal + gain) ** 2 / (denom + costs)
        score[mask] = -np.inf
        pick = score.argmax(axis=1)
        selected[:, step] = pick
        mask[rows, pick] = True
        signal[:, 0] += gain[rows, pick]
        denom[:, 0] += costs[rows, pick]
    assert np.all(mask.sum(axis=1) == budget)
    yield 'Greedy', selected
    keep = signal - gain[rows[:, None], selected]
    base = denom - costs[rows[:, None], selected]
    scores = (keep[:, :, None] + gain[:, None, :])**2 / (base[:, :, None] + costs[:, None, :])
    scores = np.where(mask[:, None, :], -np.inf, scores)
    slot, new = np.divmod(scores.reshape(USERS, -1).argmax(axis=1), count)
    swap = selected.copy()
    improve = scores[rows, slot, new] > (signal**2 / denom)[:, 0]
    swap[rows[improve], slot[improve]] = new[improve]
    assert np.all(bound(gain, swap) >= bound(gain, selected) - 1e-10)
    assert np.all(np.diff(np.sort(swap,axis=1),axis=1)>0)
    yield 'Swap', swap
    yield 'All', np.tile(np.arange(count), (USERS, 1))


def bound(gain, selected):
    useful = np.take_along_axis(gain, selected, axis=1)
    noise = 1 + gain.sum(axis=0)[selected]
    return np.log2(1 + ANT * useful.sum(axis=1) ** 2 / (useful * noise).sum(axis=1))


def instantaneous(gain, drop, methods):
    rng = np.random.default_rng([SEED, drop, 701])
    shape = (128, len(gain.T), ANT, USERS)
    channel = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * np.sqrt(gain.T[:, None, :] / 2)
    gram = channel.conj().swapaxes(-1, -2) @ channel
    for name, selected in methods.items():
        combined = gram[:, selected, np.arange(USERS)[:, None], :].sum(axis=2)
        power = combined.diagonal(axis1=1, axis2=2).real.copy()
        combined[:, np.arange(USERS), np.arange(USERS)] = 0
        sinr = power ** 2 / (power + (abs(combined) ** 2).sum(axis=2))
        yield name, np.log2(1 + sinr).mean(axis=0)


def run():
    with (OUT / 'users.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'drop', 'method', 'user', 'bound', 'instant', 'air', 'links'])
        for case, height, aerial, budget in [('B2',80,8,2), ('B4',80,8,4), ('B8',80,8,8), ('H40',40,8,4), ('H120',120,8,4), ('Ground',80,0,4), ('Small',80,3,3)]:
            count = 12 if case == 'Small' else 32
            for drop in range(200):
                pos, dist, gain = network(drop, height, aerial, count)
                methods = dict(choose(pos, dist, gain, budget))
                if case == 'Small':
                    sets = np.array(list(combinations(range(count), budget)))
                    values = np.log2(1 + ANT * gain[:, sets].sum(axis=2)**2 / (gain[:, sets] * (1 + gain.sum(axis=0)[sets])).sum(axis=2))
                    methods['Exact'] = sets[values.argmax(axis=1)]
                    for name, selected in methods.items():
                        if name != 'All':
                            assert np.all(bound(gain, selected) <= values.max(axis=1) + 1e-10)
                check = dict(instantaneous(gain, drop, methods)) if case == 'B4' else {}
                for name, selected in methods.items():
                    for user, rate in enumerate(bound(gain, selected)):
                        writer.writerow([case, drop, name, user, rate, check[name][user] if check else '', int((selected[user] >= count-aerial).sum()), selected.shape[1]])


def summarize():
    import pandas as pd
    data = pd.read_csv(OUT / 'users.csv')
    with (OUT / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case','method','sum','sd','p05','air_pct','diff_vs_power','half95','instant','instant_diff','instant_half95'])
        for case, group in data.groupby('case'):
            totals = group.groupby(['drop','method'])[['bound','instant']].sum(min_count=1).unstack()
            for name, sub in group.groupby('method'):
                rates = totals['bound'][name]
                delta = rates - totals['bound']['Power']
                fast = totals['instant'][name]
                diff = fast - totals['instant']['Power']
                numbers = [rates.mean(), rates.std(), sub.bound.quantile(.05), 100*sub.air.sum()/sub.links.sum(), delta.mean(), 1.96*delta.sem(), fast.mean(), diff.mean(), 1.96*diff.sem()]
                writer.writerow([case, name, *[number if np.isfinite(number) else '' for number in numbers]])
    if len(data) != 103200 or data.duplicated(['case','drop','method','user']).any():
        raise ValueError('Incomplete or duplicate user observations')
    print('Validated', len(data), 'user-method observations')


if __name__ == '__main__':
    run()
    summarize()
