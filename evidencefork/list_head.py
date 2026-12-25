"""Listwise passage and abstention logits for the MiniLM review model."""
import math
import re

import numpy as np
import torch
from torch import nn
from scipy.special import softmax

from .review import check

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
        out.append([a, b, z.mean(), z.std(), a - b, en, p[j], np.mean(z > 0), np.log(n), int(j) / n, int(j == 0), np.log1p(len(qq)), np.log1p(len(c)), np.log1p(len(dd)), ratio(qq, dd), ratio(qq, c), ratio(dd, c), int(bool(re.search('\\d', ss[j]))), int(q.lower().startswith(('how many', 'when', 'what year', 'how long', 'how much'))), int(q.lower().startswith(('what is', 'what are', 'who is', 'who was')))])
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
            vals.append([z, gap, z - s.mean(), float((s > z).mean()), (z - s.mean()) / max(0.25, s.std()), float(j == 0), j / total, math.log1p(len(u)), len(qq & u) / max(1, len(qq)), jac(qq, u), len(tt & u) / max(1, len(tt)), int(number and bool(re.search('\\d', a))), max((jac(u, v) for k, v in enumerate(sa) if k != j), default=0.0)])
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
    return dict(mask=arr(mask, torch.bool), idx=arr(idx, torch.long), score=arr(np.concatenate(rank)), n=counts, query=arr(features(rows, rank) if q is None else q), qh=arr(hid), h=arr(h), pair=sentence_features(rows, rank) if sent else None)

def select(pkg, ids):
    mask = pkg['mask'][ids]
    idx = pkg['idx'][ids]
    return (idx, mask)

def transform(pkg, stats):
    return {**pkg, **{k: ((pkg[k] - m) / s).clamp(-6, 6) for k, (m, s) in stats.items()}}

def dims(pkg, mode):
    return {k: pkg[k].shape[1] for k in (['pair', 'h', 'query', 'qh'] if mode == 'null' else ['query', 'qh'])}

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

class Gate(nn.Module):

    def __init__(self, d, mode):
        super().__init__()
        self.mode = mode
        self.q = Unit(d['query'], d['qh'], 1 if mode in ['null', 'mlp'] else 2)
        if mode == 'null':
            self.p = Unit(d['pair'], d['h'], 1)
            self.res = nn.Parameter(torch.tensor(0.55))

    def forward(self, x, i):
        z = self.q(x['query'][i], x['qh'][i])
        ix, mask = select(x, i)
        base = x['score'][ix]
        if self.mode == 'null':
            s = self.res * base
            s = s.masked_scatter(mask, s[mask] + self.p(x['pair'][ix[mask]], x['h'][ix[mask]]).squeeze(-1))
            scores = s.masked_fill(~mask, -10000000.0)
            a = torch.cat((scores, z), 1)
            conf = scores.amax(1) - a.logsumexp(1)
            return (scores, a, conf, conf.exp())
        raise ValueError("Expected the fitted null model")


def use4(net, x, mode, va):
    net.eval()
    n = len(va)
    scores = np.full((n, 4), -10000.0)
    null = np.zeros(n)
    prob = np.zeros(n)
    values = np.zeros(n)
    with torch.inference_mode():
        for i in range(0, n, 128):
            j = va[i:i + 128]
            ii = slice(i, i + len(j))
            s, z, c, p = net(x, j)
            scores[ii, :s.shape[1]] = s.numpy()
            if mode == 'null':
                null[ii] = z[:, -1].numpy()
            prob[ii] = p.numpy()
            values[ii] = c.numpy()
    check(np.isfinite(scores).all() and np.isfinite(prob).all(), 'scores')
    return dict(s=scores, nu=null, p=prob, c=values, va=va)
