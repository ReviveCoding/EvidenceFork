'Agreement-supervised answer triggering from frozen scores and embeddings.'
import re, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.special import softmax, logsumexp


def check(condition, message):
    if not condition:
        raise ValueError(message)


def features(rows, scores):

    def words(q):
        return set(re.findall("[\\w']+", q.casefold()))
    out = []
    for (q, d, ss), s in zip(rows, scores):
        z = np.asarray(s, float)
        n = len(z)
        j = z.argmax()
        a = z[j]
        b = np.partition(z, -2)[-2] if n > 1 else a
        p = softmax(z)
        en = -np.dot(p, np.log(np.maximum(p, 1e-100)))
        qq, dd, c = map(words, (q, d, ss[j]))
        ratio = lambda q, x: len(q & x) / max(1, len(q))
        out.append([a, b, z.mean(), z.std(), a - b, en, p[j], np.mean(z > 0), np.log(n), int(j) / n,
            int(j == 0), np.log1p(len(qq)), np.log1p(len(c)), np.log1p(len(dd)), ratio(qq, dd),
            ratio(qq, c), ratio(dd, c), int(bool(re.search('\\d', ss[j]))),
            int(q.lower().startswith(('how many', 'when', 'what year', 'how long', 'how much'))),
            int(q.lower().startswith(('what is', 'what are', 'who is', 'who was')))])
    return np.array(out, dtype=np.float64)


def words(x):
    return set(re.findall("[\\w']+", x.lower()))


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def arr(x, dtype=torch.float32):
    y = torch.as_tensor(x, dtype=dtype)
    check(torch.isfinite(y).all(), 'nonfinite data')
    return y


def sentence_features(rows, rank):
    vals = []
    for (q, title, ss), r in zip(rows, rank):
        qq, tt = (words(q), words(title))
        sa = [words(s) for s in ss]
        s = np.array(r, float)
        b = np.sort(s)
        total = len(s)
        wh = q.lower().split(' ')[0]
        number = wh == 'when' or bool(re.search('^how (many|much|old|long|tall)', q.lower()))
        for j, (a, z, u) in enumerate(zip(ss, s, sa)):
            gap = z - (b[-2] if z == b[-1] and len(b) > 1 else b[-1])
            vals.append([z, gap, z - s.mean(), float((s > z).mean()), (z - s.mean()) / max(0.25,
                s.std()), float(j == 0), j / total, math.log1p(len(u)), len(qq & u) / max(1, len(qq)),
                jac(qq, u), len(tt & u) / max(1, len(tt)), int(number and bool(re.search('\\d', a))),
                max((jac(u, v) for k, v in enumerate(sa) if k != j), default=0.0)])
    return arr(vals)


def bundle(rows, rank, h, sent=True, q=None):
    counts = np.array(list(map(len, rank)))
    n = len(rows)
    offs = np.cumsum(np.r_[0, counts[:-1]])
    top = np.array([np.argmax(s) for s in rank])
    idx = offs[:, None] + np.arange(counts.max())[None, :]
    mask = np.arange(counts.max())[None, :] < counts[:, None]
    idx[~mask] = 0
    check(n == len(rank) and np.all(counts > 0), 'counts')
    if h is None:
        h = np.zeros((sum(counts), 1), np.float32)
    check(h.shape[0] == sum(counts), 'hidden rows')
    pool = np.add.reduceat(h, offs, axis=0) / counts[:, None]
    hid = np.c_[h[offs + top], pool]
    return dict(mask=arr(mask, torch.bool), idx=arr(idx, torch.long), score=arr(np.concatenate(rank)),
        n=counts, query=arr(features(rows, rank) if q is None else q), qh=arr(hid), h=arr(h),
        pair=sentence_features(rows, rank) if sent else None)


def select(pkg, ids):
    mask = pkg['mask'][ids]
    idx = pkg['idx'][ids]
    return (idx, mask)


def standard(x, sub):
    m = x[sub].mean(0)
    s = x[sub].std(0, unbiased=False)
    s[s < 1e-06] = 1
    return (m, s)


def norm_state(pkg, tr, fields):
    ix, mask = select(pkg, tr)
    return {k: standard(pkg[k], ix[mask] if k in ['pair', 'h'] else tr) for k in fields}


def transform(pkg, stats):
    return {**pkg, **{k: ((pkg[k] - m) / s).clamp(-6, 6) for k, (m, s) in stats.items()}}


def cues(xs, rank, h):
    z = features(xs, rank)
    offset = 0
    ext = []
    prior = []
    for (q, title, ss), scores in zip(xs, rank):
        n = len(ss)
        s = np.array(scores, float)
        idx = np.argsort(-s, kind='stable')
        j = idx[0]
        other = idx[1:]
        dup = np.array([jac(words(ss[j]), words(ss[k])) for k in other])
        gaps = s[j] - s[other]
        dist = np.sqrt(np.mean((h[offset + other] - h[offset + j]) ** 2, axis=1))
        offset += n

        def masses(d, g):
            if not len(d):
                return 3.0
            return float(np.clip(-logsumexp(-0.65 * g + np.log(1 - 0.85 * d)), -3.0, 3.0))
        prior.append([masses(dup, gaps), masses(0 * dup, gaps), masses(dup, 0 * gaps)])

        def stats(x):
            return [x.max(), x.mean(), x[0]] if len(x) else [0.0] * 3
        a = softmax(0.5 * s)
        ent = -np.sum(a * np.log(a.clip(1e-15)))
        qq = words(q)
        flag_num = bool(re.search('\\d', ss[j]))
        st = q.lower().strip()
        wh = [int(st.startswith(w + ' ')) for w in ('what', 'how', 'when', 'who', 'why', 'where',
            'which', 'is', 'can', 'does')]
        ext.append([*stats(dup), sum(dup > 0.5), *stats(gaps), sum(gaps < 1), *stats(dist), ent,
            ent / max(1.0, np.log(n)), a[j], (a ** 2).sum(), np.mean(np.abs(s - s.mean())), *wh,
            int(' of ' in st), int(' in ' in st), float(flag_num),
            len(qq - words(title) - words(ss[j])), len(qq - words(title)), len(words(ss[j]) - qq),
            jac(qq - words(title), words(ss[j])), int(st.startswith('what is the')),
            len(re.findall('\\d+', q)), int('?' in q),
            int(bool(re.search('\\b(?:born|died|published|founded|located|established)\\b',
            ss[j].lower()))), len(re.findall('\\b[A-Z]\\w+', ss[j]))])
    return (np.c_[z, ext], arr(prior))


def raw_pack(xs, rank, h):
    q, pri = cues(xs, rank, h)
    out = bundle(xs, rank, h, sent=False, q=q)
    return (out, q, pri)


def dims(pkg, mode):
    return {k: pkg[k].shape[1] for k in (['pair', 'h', 'query', 'qh'] if mode == 'null' else ['query',
        'qh'])}


class Unit(nn.Module):
    def __init__(self, d, h, out):
        super().__init__()
        self.vec = nn.Sequential(nn.Dropout(0.4), nn.Linear(h, 16), nn.Tanh(), nn.Dropout(0.2))
        self.mix = nn.Sequential(nn.Linear(d + 16, 32), nn.SiLU(), nn.Dropout(0.2), nn.Linear(32, out))
        self.linear = nn.Linear(d, out)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, h):
        return self.linear(x) + self.mix(torch.cat([x, self.vec(h)], -1))


def batches(tr, seed, epochs, n=64):
    gen = np.random.default_rng(seed)
    for e in range(epochs):
        ix = gen.permutation(tr)
        yield [ix[j:j + n] for j in range(0, len(tr), n)]


def probabilities(a, b):
    qa = np.asarray(a, float)
    qb = np.asarray(b, float)
    check(qa.shape == qb.shape and len(a) > 0, 'rival lists')
    u = qa.argmax()
    v = qb.argmax()
    agree = int(u == v)
    p = softmax(0.5 * qb)
    mask = np.arange(len(b)) != u
    alt = qb[mask].max() if mask.any() else qb[u]
    margin = float(qb[u] - alt)
    return [agree, float(qb[u]), float(qb[v]), margin, float(p[u]), float(p[v]),
        float((qb > qb[u]).mean()), float(qa[u] - qa[v]), float((qa > qa[v]).mean()),
        float(np.sum(softmax(0.5 * qa) * p)), float(qb.mean()), float(qb.std()),
        float(np.logaddexp.reduce(qb) - qb.max())]
SIDE = 13
TYPES = ['single', 'target', 'feedback', 'linear', 'shuffled', 'dual']


def comparison(primary, other):
    check(len(primary) == len(other), 'rival count')
    return np.array([probabilities(a, b) for a, b in zip(primary, other)], dtype=np.float32)


def prepare(x, rank, h):
    if h is None:
        h = np.zeros((sum(map(len, rank)), 1), dtype=np.float32)
    out, q, _ = raw_pack(x, rank, h)
    return (out, np.asarray(q, np.float32))


def inputs(cache, mode, col=None):
    out, q = cache
    if mode[1:] == 'dual':
        check(col is not None and col.shape == (len(q), SIDE), 'extra encoder required')
    else:
        check(col is None, 'privileged information cannot reach single-encoder inference')
        col = np.zeros((len(q), SIDE), np.float32)
    return {**out, 'query': arr(np.column_stack((q, col)))}


def teacher(col):
    return arr(col[:, [0, 4]])


class Agreement(nn.Module):
    def __init__(self, d, mode):
        super().__init__()
        check(mode[0] in 'DE' and mode[1:] in TYPES, 'mode')
        self.mode = mode
        self.q = Unit(d['query'], d['qh'], 4)

    def compute(self, x, i):
        v = self.q(x['query'][i], x['qh'][i])
        a, b, g, r = v.unbind(1)
        if self.mode[1:] in ['feedback', 'linear', 'shuffled']:
            b = b + 0.35 * (g + r)
        if self.mode.startswith('D'):
            a = a - math.log(2.0)
            out = F.log_softmax(torch.stack([a + 0.5 * b, a - 0.5 * b, torch.zeros_like(a)], 1), 1)
        else:
            out = torch.stack([F.logsigmoid(a) + F.logsigmoid(b), F.logsigmoid(a) + F.logsigmoid(-b),
                F.logsigmoid(-a)], 1)
        return (out, v[:, 2:])

    def forward(self, x, i):
        z, _ = self.compute(x, i)
        ix, mask = select(x, i)
        return (x['score'][ix].masked_fill(~mask, -10000000.0), z, z[:, 0], z[:, 0].exp())


def training_targets(mode, aux, tr, seed):
    if mode[1:] not in ['feedback', 'target', 'shuffled']:
        return None
    t = torch.full_like(aux, float('nan'))
    ids = tr if mode[1:] != 'shuffled' else np.random.default_rng(seed + 773).permutation(tr)
    t[tr] = aux[ids]
    return t


def fit_answer(rows, scores, hidden, peer_scores, labels, seed=17, epochs=10, mode='Etarget'):
    """Train on aligned lists. Targets are correct first answer, wrong first answer or absent (0, 1 or 2)."""
    check(mode in ('Etarget', 'Dtarget', 'Esingle', 'Dsingle'), 'single-encoder modes only')
    torch.manual_seed(seed)
    pkg = inputs(prepare(rows, scores, hidden), mode)
    ids = np.arange(len(rows))
    shape = dims(pkg, mode)
    net = Agreement(shape, mode)
    norm = norm_state(pkg, ids, shape)
    x = transform(pkg, norm)
    target = teacher(comparison(scores, peer_scores)) if mode.endswith('target') else None
    y = torch.as_tensor(labels, dtype=torch.long)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.03, foreach=False)
    for epoch in batches(ids, seed, epochs):
        for ix in epoch:
            opt.zero_grad(set_to_none=True)
            p, aux = net.compute(x, ix)
            loss = F.nll_loss(p, y[ix])
            if target is not None:
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(aux, target[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return (net.eval(), norm)


@torch.inference_mode()
def predict_answer(fit, rows, scores, hidden):
    """Predict three state probabilities with the primary encoder only."""
    net, norm = fit
    pkg = inputs(prepare(rows, scores, hidden), net.mode)
    return net.compute(transform(pkg, norm), np.arange(len(rows)))[0].exp().numpy()
