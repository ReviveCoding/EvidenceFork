'Exact and approximate value of information for small disjunctive rules.'
from functools import lru_cache
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def execution(graph, x):
    return any((all((x[i] == 1 for i in edge)) for edge in graph))


def alter(x, i, v):
    return x[:i] + (v,) + x[i + 1:]


def scenarios(edges, seed, number, q):
    rng = np.random.default_rng(seed)
    for _ in range(number):
        src = rng.integers(0, 2, 8)
        p = np.array(q)[src]
        p = np.clip(p, 0.06, 0.94)
        truth = tuple((rng.random(8) < p).astype(int).tolist())
        unseen = rng.choice(8, size=4, replace=False)
        initial = tuple((-1 if i in unseen else y for i, y in enumerate(truth)))
        fees = rng.uniform(0.02, 0.22, 8)
        priority = rng.permutation(8)
        yield (initial, truth, fees, src, priority)


def value_tree(edges, probs, fees):

    @lru_cache(None)
    def positive(x):
        if execution(edges, x):
            return 1.0
        if -1 not in x:
            return 0.0
        i = x.index(-1)
        return expect(x, i, positive)

    def expect(x, i, nextfn):
        return probs[i] * nextfn(alter(x, i, 1)) + (1 - probs[i]) * nextfn(alter(x, i, 0))

    def stop(x):
        return 0.0 if execution(edges, x) else positive(x)

    def price(x, i, fn):
        return fees[i] + expect(x, i, fn)

    def options(x):
        if execution(edges, x):
            return []
        return [j for j, k in enumerate(x) if k < 0]

    @lru_cache(None)
    def exact(x):
        return min([stop(x)] + [price(x, i, exact) for i in options(x)])

    def features(x, i):
        o = options(x)
        single = stop(x) - price(x, i, stop)
        best = single
        for j in o:
            if i != j:
                best = max(best, stop(x) - price(x, i, lambda y: min(stop(y), price(y, j, stop))))
        degree = sum((i in e and all((x[j] != 0 for j in e)) for e in edges))
        return [1.0, probs[i], fees[i], single, best, degree / len(edges), len(o) / 4, positive(x),
            best - single]

    def targets(x):
        for i in options(x):
            yield (features(x, i), stop(x) - price(x, i, exact))
    return (stop, price, options, exact, features, targets)


def ridge(x, y):
    a = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.solve(a.T @ a + 0.03 * np.eye(a.shape[1]), a.T @ y)


def fit_values(reg, guard):
    x = []
    y = []
    for j, (_, edges) in enumerate(reg['fit']):
        guard()
        for init, _, fees, src, _ in scenarios(edges, 601 + j, 12, [0.6, 0.8]):
            targets = value_tree(edges, np.take([0.6, 0.8], src), fees)[-1]
            for feat, t in targets(init):
                x.append(feat)
                y.append(t)
    return ridge(x, y).tolist()


def selector(env, policy, model, priority):
    stop, price, options, exact, features, _ = env

    def pick(x):
        o = options(x)
        if not o or stop(x) == 0:
            return None
        if policy in ('random', 'cheapest'):
            return min(o, key=lambda i: priority[i] if policy == 'random' else price(x, i, lambda y: 0.0))
        if policy in ('exact', 'guided'):
            ranked = sorted(o, key=lambda i: -np.dot(features(x, i), model)) if policy == 'guided' else o
            result = (stop(x), -1)
            for i in ranked:
                if policy == 'guided' and price(x, i, lambda y: 0.0) > result[0]:
                    continue
                result = min(result, (price(x, i, exact), i))
            return None if result[1] < 0 else result[1]
        require(policy in ('one', 'pair', 'learned'), 'policy')

        def score(i):
            f = features(x, i)
            return f[3] if policy == 'one' else f[4] if policy == 'pair' else np.dot(f, model)
        gain, i = max([(0.0, 1)] + [(score(j), -j) for j in o])
        return None if i == 1 else -i
    return pick


def replay(edges, scenario, q, model, policy):
    x, truth, fees, src, priority = scenario
    env = value_tree(edges, np.take(q, src), fees)
    pick = selector(env, policy, model, priority)
    route = []
    cost = 0.0
    while True:
        i = pick(x)
        if i is None:
            break
        require(i not in route and x[i] < 0, 'not an available query')
        route.append(i)
        cost += float(fees[i])
        x = alter(x, i, truth[i])
    act = execution(edges, x)
    actual = execution(edges, truth)
    require(not act or actual, 'missing certificate')
    return ([cost + int(actual and (not act)), cost, len(route), int(actual and (not act)), int(actual),
        int(act)], route)
