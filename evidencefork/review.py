'CPU review model with signed evidence routing and listwise action selection.'
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace as Box
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def check(condition, message):
    if not condition:
        raise ValueError(message)
COUNT = 8
KEYS = frozenset(['scores', 'initial', 'attributes', 'links', 'valid'])


@dataclass(frozen=True)
class Inputs:
    scores: np.ndarray
    initial: np.ndarray
    attributes: np.ndarray
    links: np.ndarray
    valid: np.ndarray

    @staticmethod
    def from_map(obj):
        check(type(obj) == dict and set(obj) == KEYS,
            'only numeric evidence, anchor, attributes, relations and mask permitted')
        return Inputs(**obj).check()

    def check(self):
        s = self.scores
        v = self.valid
        r = self.links
        x = self.attributes
        a = self.initial
        for q in [a, s, v, x, r]:
            check(isinstance(q, np.ndarray) and q.dtype.kind in 'fiub', 'only numerical arrays')
        check(s.ndim == 2 and s.shape == v.shape and (v.dtype == bool), 'score mask')
        n, m = s.shape
        check(1 <= m <= 96 and a.shape == (n,) and (a.dtype.kind == 'i'), 'choices')
        check(x.shape[:2] == s.shape and x.ndim == 3 and (r.shape == (n, m, m, COUNT)), 'feature geometry')
        ok = v.any(1)
        check(np.all(a[~ok] == -1) and np.all(a[ok] >= 0) and np.all(a[ok] < m) and np.all(v[ok, a[ok]]),
            'anchor must be legal, empty=-1')
        check(np.isfinite(s[v]).all() and np.isfinite(x[v]).all() and np.isfinite(r[v[:, :, None] & v[:,
            None, :]]).all(), 'valid input must be finite')
        check(np.all((s[v] >= 0) & (s[v] <= 1)), 'score range')
        return self

    @property
    def n(self):
        return len(self.initial)

    def take(self, index):
        return Inputs(**{k: getattr(self, k)[index] for k in KEYS})

    def as_dict(self):
        return {k: getattr(self, k) for k in KEYS}

    def permute(self, ids):
        i = np.arange(self.n)
        j = np.argsort(ids, axis=1)
        legal = np.where(self.initial < 0, -1, j[i, self.initial])
        return Inputs(self.scores[i[:, None], ids], legal, self.attributes[i[:, None], ids],
            self.links[i[:, None, None], ids[:, :, None], ids[:, None, :]], self.valid[i[:, None], ids])

    def clean(self):
        m = self.valid
        return Inputs(np.where(m, self.scores, 0.0).astype('f'), self.initial.astype('int64'),
            np.where(m[:, :, None], self.attributes, 0.0).astype('f'), np.where((m[:, :, None] & m[:,
            None, :])[:, :, :, None], self.links, 0.0).astype('f'), m)


def join(packs):
    return Inputs(**{k: np.concatenate([getattr(p, k) for p in packs], axis=0) for k in KEYS})


@dataclass(frozen=True)
class Decision:
    choice: np.ndarray
    confidence: np.ndarray
    changed: np.ndarray
    support: list
    delta: np.ndarray
    uncertainty: np.ndarray


def checked(inp):
    if type(inp) is dict:
        return Inputs.from_map(inp)
    check(type(inp) == Inputs, 'strict schema')
    return inp.check()


def restore(inp):
    inp = checked(inp)
    i = np.arange(inp.n)
    a = inp.initial.copy()
    p = np.where(a < 0, 0, inp.scores[i, a])
    return Decision(a, p, np.zeros_like(a, bool), [[] if z < 0 else [int(z)] for z in a],
        np.zeros_like(a, float), np.zeros_like(a, float))


def normalize(inp):
    x = inp.clean().attributes[inp.valid]
    if not len(x):
        raise ValueError('empty training evidence')
    avg = x.astype('d').mean(0)
    sd = x.astype('d').std(0)
    sd[sd < 1e-05] = 1
    return (avg.astype('f'), sd.astype('f'))


def tr(x):
    return torch.from_numpy(np.ascontiguousarray(x))


def tensors(inp, norm, mode, seed):
    v = inp.clean()
    x = np.clip((v.attributes - norm[0]) / norm[1], -5.0, 5.0)
    idx = v.initial[:, None] == np.arange(x.shape[1])
    g = v.links.copy()
    if mode == 'no_link':
        g[:] = 0.0
    if mode == 'shuffle':
        for i, j in enumerate(v.valid):
            kk = np.flatnonzero(j)
            if len(kk) > 1:
                key = [(hashlib.blake2b(v.attributes[i, t].tobytes() + v.scores[i, t].tobytes(),
                    digest_size=8).digest(), t) for t in kk]
                key.sort()
                kk = np.array([t for _, t in key], int)
                h = hashlib.blake2b(b''.join((b for b, _ in key)), digest_size=8).digest()
                rng = np.random.default_rng(seed + 352 + int.from_bytes(h, 'little'))
                p = kk.copy()
                rng.shuffle(p)
                if np.array_equal(p, kk):
                    p = np.roll(p, 1)
                g[i][:, kk] = g[i][:, p].copy()

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a))
    feat = np.concatenate([x, v.scores[..., None], idx[..., None]], axis=2).astype('f')
    return (tensor(feat), tensor(v.scores), tensor(v.initial), tensor(g), tensor(v.valid))
ARMS = ['direct', 'direct_gain', 'residual', 'branch', 'uv', 'no_link', 'shuffle', 'E4']


def decode(z, s, a, kind):
    ids = torch.arange(len(z))
    anchor = a.clamp_min(0)
    q = z[..., 0].sigmoid()
    direct = z[..., 1]
    ds = z[..., 2]
    residual = z[..., 3] + s - s[ids, anchor, None]
    logits = z[..., 4:7]
    if kind in ('uv', 'E4', 'no_link', 'shuffle'):
        u = (logits[..., 0] - logits[..., 2]).sigmoid()
        v = (logits[..., 1] - logits[..., 2]).sigmoid()
        p = torch.stack([u * v, u * (1 - v), 1 - u], -1)
    else:
        p = logits.softmax(-1)
    pos = z[..., 7].sigmoid()
    neg = z[..., 8].sigmoid()
    delta = p[..., 0] * pos - p[..., 1] * neg
    sd = (p[..., 0] * pos.square() + p[..., 1] * neg.square() - delta.square()).clamp_min(1e-06).sqrt()
    value = direct - direct[ids, anchor, None]
    choices = {'direct': value, 'direct_gain': ds, 'residual': residual}
    diff = choices.get(kind, delta)
    return Box(gain=diff, scale=sd, confidence=q, plus=pos, minus=neg, prob=p, raw=direct, reg=ds,
        res=residual, expected=delta, center=value)


def utility_loss(z, s, a, mask, truth, quality, kind, config):
    b = decode(z, s, a, kind)
    ids = torch.arange(len(z))
    diff = truth - truth[ids, a, None]
    valid = mask & (a[:, None] != torch.arange(mask.shape[1]))
    nonzero = diff.abs() > 1e-06
    k = torch.where(nonzero, (diff < 0).long(), 2)
    loglik = -torch.log(b.prob.gather(-1, k[..., None]).squeeze(-1).clamp_min(1e-07))
    mag = torch.where(diff > 0, (b.plus - diff).square(), (b.minus + diff).square())

    def avg(val, m):
        return ((val * m).sum(1) / m.float().sum(1).clamp_min(1)).mean()
    score = F.binary_cross_entropy_with_logits(z[..., 0], quality, reduction='none')
    base = avg(score + (b.raw - truth).square(), mask)
    reg = avg((b.reg - diff).square() + (b.res - diff).square() + (b.expected - diff).square(), valid)
    mixture = avg(loglik, valid) + avg(mag, valid & nonzero)
    return base + config['gain_weight'] * reg + config['risk_weight'] * mixture


class ReviewNet(nn.Module):
    def __init__(self, dim, width, kind):
        super().__init__()
        h = width
        self.mode = kind
        self.node = nn.Sequential(nn.Linear(4 * (dim + 2), h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(0.12))
        self.affinity = nn.Sequential(nn.Linear(COUNT + 2 * h + 2, h), nn.SiLU(), nn.Linear(h, h + 2))
        self.marginal = nn.Sequential(nn.Linear(4 * h, 2 * h), nn.SiLU(), nn.Linear(2 * h, 2))
        self.compare = nn.Sequential(nn.Linear(4 * h + 2, 2 * h), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(2 * h, 7))

    def forward(self, x, s, a, r, m):
        n, k = s.shape
        rows = torch.arange(n)
        idx = a.clamp_min(0)
        feats = torch.cat([x, torch.tanh(3.0 * x), torch.tanh(3.0 * (x - 1.0)),
            torch.tanh(3.0 * (x + 1.0))], -1)
        u = self.node(feats)
        w = m.float()
        context = ((u * w[..., None]).sum(1) / w.sum(1).clamp_min(1.0)[:, None])[:, None].expand_as(u)
        i = u[:, :, None].expand(-1, -1, k, -1)
        j = u[:, None].expand(-1, k, -1, -1)
        valid = m[:, :, None] & m[:, None, :] & ~torch.eye(k, dtype=torch.bool)[None]
        if self.mode == 'no_link':
            valid = torch.zeros_like(valid)
        confidence = (s + 0.02).log()
        gap = confidence[:, None] - confidence[:, :, None]
        signed = self.mode in ('E4', 'shuffle', 'no_link')
        comp = torch.stack([gap, gap.abs()], -1)
        xij = torch.cat([i, j, r, comp], -1)
        h = self.affinity(xij)
        evidence = h[..., 2:].tanh()
        logits = h[..., :2]
        if signed:
            sim = r[..., 2].clamp(0.0, 1.0)
            duplication = (sim * valid).sum(1)
            support = r[..., 0] / (1.0 + duplication[:, None])
            contradiction = r[..., 1]
            logits = logits + torch.stack([1.8 * support - 0.65 * contradiction + 0.3 * gap,
                1.8 * contradiction - 0.65 * support + 0.3 * gap], -1)
        attn = logits.masked_fill(~valid[..., None], -10000.0).softmax(2) * valid[..., None]
        if signed:
            route = torch.stack([0.3 + support, -0.3 - contradiction], -1)
            piles = attn * route
        else:
            piles = attn
        pair = (piles[..., None] * evidence[..., None, :]).sum(2)
        nodes = torch.cat([u, context, pair[:, :, 0], pair[:, :, 1]], -1)
        direct = self.marginal(nodes)
        begin = u[rows, idx, None].expand_as(u)
        prior = direct[rows, idx, None].expand_as(direct)
        diff = direct - prior
        residual = self.compare(torch.cat([u, begin, pair[:, :, 0], pair[:, :, 1], diff], -1))
        return (torch.cat([direct, residual], -1), attn.mean(-1))


def ordinal_loss(pred, truth, mask):
    d = truth[:, :, None] - truth[:, None, :]
    weight = d.relu() * (mask[:, :, None] & mask[:, None, :])
    diff = pred[:, :, None] - pred[:, None, :]
    norm = weight.sum((1, 2))
    loss = (weight * F.softplus(-4.0 * diff)).sum((1, 2)) / norm.clamp_min(1e-07)
    return loss.mean()


def objective(z, s, a, mask, truth, quality, kind, config):
    return utility_loss(z, s, a, mask, truth, quality, kind, config) + config.get('ordinal_weight',
        0.3) * ordinal_loss(z[..., 1], truth, mask)


def seedfix(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def build(dim, kind, config):
    check(kind in ARMS, 'unknown scoring method')
    return (ReviewNet(dim, config['width'], kind), objective)


def fit_review(inp, truth, quality, *, seed=17, kind='E4', penalty=0.0, cost=0.0, mix=0.0, **options):
    """Train on numeric evidence. Set the switching policy using training folds only."""
    config = dict(width=20, epochs=9, batch=192, lr=0.003, gain_weight=0.8, risk_weight=1.0,
        ordinal_weight=0.3)
    check(set(options) <= set(config), 'unknown optimizer or model option')
    config.update(options)
    check(0 <= mix <= 1 and penalty >= 0 and (cost >= 0), 'switch policy')
    fit = train(inp, np.asarray(truth), np.asarray(quality), kind, config, seed)
    fit.policy = dict(penalty=penalty, cost=cost, mix=mix)
    return fit


def train(inp, truth, quality, kind, config, seed):
    inp = checked(inp)
    check(np.all(inp.initial >= 0) and truth.shape == quality.shape == inp.scores.shape, 'training shapes')
    check(np.isfinite(truth).all() and np.isfinite(quality).all() and (np.max(quality) <= 1.000001) and (np.min(quality) >= 0),
        'labels')
    seedfix(seed)
    norm = normalize(inp)
    net, objective = build(inp.attributes.shape[-1], kind, config)
    opt = torch.optim.AdamW(net.parameters(), lr=config['lr'], weight_decay=0.04, foreach=False)
    rng = np.random.default_rng(seed)
    v = tensors(inp, norm, kind, seed)
    obj = tr(truth.astype('f'))
    qy = tr(quality.clip(0, 1).astype('f'))
    losses = []
    for ep in range(config['epochs']):
        net.train()
        total = 0.0
        order = rng.permutation(inp.n)
        for i in range(0, inp.n, config['batch']):
            ix = order[i:i + config['batch']]
            x, s, a, l, m = [u[ix] for u in v]
            z, _ = net(x, s, a, l, m)
            loss = objective(z, s, a, m, obj[ix], qy[ix], kind, config)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(ix)
        losses.append(total / inp.n)
    return Box(net=net.eval(), norm=norm, seed=seed, config=config, kind=kind, history=losses,
        params=sum((p.numel() for p in net.parameters())), policy=None)


@torch.inference_mode()
def predict(fit, inp):
    inp = checked(inp)
    tt = tensors(inp, fit.norm, fit.kind, fit.seed)
    vs = defaultdict(list)
    for i in range(0, inp.n, 256):
        x, s, a, r, m = [v[i:i + 256] for v in tt]
        z, w = fit.net(x, s, a, r, m)
        b = decode(z, s, a, fit.kind)
        for k in ['gain', 'scale', 'confidence', 'prob', 'expected', 'center', 'reg', 'res']:
            vs[k].append(getattr(b, k).numpy())
        vs['weight'].append(w.numpy())
    return {k: np.concatenate(v, axis=0) for k, v in vs.items()}


def decision(inp, result, policy):
    v = inp.valid
    ids = np.arange(inp.n)
    m = v.copy()
    m[ids, inp.initial] = False
    size = np.sqrt(2 * np.log1p(m.sum(1)))[:, None]
    mix = policy.get('mix', 0.0)
    utility = (1 - mix) * result['gain'] + mix * result.get('center', result['gain'])
    risk = result['scale'] * size
    net = utility - policy['penalty'] * risk - policy['cost']
    net = np.where(m, net, -np.inf)
    best = net.argmax(1)
    tied = (net == net[ids, best, None]).sum(1) > 1
    switched = (net[ids, best] > 1e-07) & ~tied
    j = np.where(switched, best, inp.initial)
    conf = np.where(j >= 0, result['confidence'][ids, j], 0.0)
    delta = utility[ids, best]
    sd = result['scale'][ids, best]
    has = m.any(1)
    support = []
    for i, z in enumerate(j):
        if z < 0:
            support.append([])
            continue
        w = result['weight'][i, z]
        extra = [int(l) for l in np.argsort(-w, kind='stable')[:2] if w[l] > 0 and v[i, l]]
        support.append(list(dict.fromkeys([int(z), int(inp.initial[i]), *extra])))
    return Decision(j, conf, switched, support, np.where(has, delta, 0.0), np.where(has, sd, 0.0))


def review(fit, inp, enabled=True):
    inp = checked(inp)
    if not enabled:
        return restore(inp)
    return decision(inp, predict(fit, inp), fit.policy)
