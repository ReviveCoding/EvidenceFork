'BM25 ranking and passage features for the five-action review model.'
from collections import Counter
import math, re
import numpy as np
from scipy.special import softmax, expit
from .review import Inputs
TOKEN = re.compile('[^\\W_]+')


def words(s):
    return TOKEN.findall(s.casefold())


def tokens(s, ko):
    if not ko:
        return words(s)
    return [t for w in words(s) for t in ([w] if len(w) <= 2 else [w[i:i + 2] for i in range(len(w) - 1)])]


def bm25(q, ss, ko=False):
    q = set(tokens(q, ko))
    v = [tokens(s, ko) for s in ss]
    n = len(v)
    avg = max(1, sum(map(len, v)) / max(n, 1))
    cnt = [Counter((t for t in l if t in q)) for l in v]
    df = Counter((k for c in cnt for k in c))
    w = {k: math.log1p((n - x + 0.5) / (x + 0.5)) for k, x in df.items()}
    scores = [sum((w[t] * 2.2 * f / (f + 1.2 * (0.25 + 0.75 * len(l) / avg)) for t,
        f in c.items())) for c, l in zip(cnt, v)]
    order = sorted(range(n), key=lambda j: (-scores[j], j))
    return (scores, order, w)
STOPWORD = set('a an and are as at be by can could did do does from for have has had how i if in is it my me may of on our or should some that the their there they this to was we were what when which who will with would you your'.split())
NEGRE = re.compile('\\b(?:cannot|not|no|never|neither|without|none|unable|refused|deny|unavailable|ineligible|doesn.t|don.t|isn.t|won.t|can.t|didn.t|aren.t|shouldn.t)\\b',
    re.I)
NUMRE = re.compile('£\\s*[\\d,]+(?:\\.\\d+)?|\\d+(?:[.,/]\\d+)*%?')


def keyterms(s):
    return [w for w in words(s) if w not in STOPWORD]


def ratios(s1, s2):
    a = set(s1)
    b = set(s2)
    n = len(a & b)
    return [n / max(len(a), 1), n / max(len(b), 1), n / max(len(a | b), 1)]


def simple(s, mask):
    sort = np.sort(s, axis=1)
    mx = sort[:, -1]
    sec = np.where(mask.sum(1) > 1, sort[:, -2], mx)
    u = softmax(s, axis=1)
    ent = -np.sum(u * np.log(u.clip(1e-30)), axis=1)
    return np.c_[mx, mx - sec, ent]


def entities(txt):
    return set((u.casefold() for u in re.findall('\\b[A-ZÀ-Þ][a-zÀ-ÿ]{2,}\\b', txt)))


def coarse(q):
    z = ' ' + q.casefold()
    return [float(z.startswith(k)) for k in [' who ', ' where ', ' which ', ' how many ', ' when ',
        ' what is ', ' why ', ' how ', ' what ', ' is ', ' does ']]


def numbers(z):
    return set(NUMRE.findall(z))


def lexical(xx):
    attr = []
    edges = []
    for d in xx:
        q = d['q']
        tt = d['title']
        ss = d['ss']
        n = len(ss)
        t = set(keyterms(tt))
        w = set(keyterms(q))
        qen = entities(q)
        qn = numbers(q)
        lex = [set(keyterms(s)) for s in ss]
        counts = Counter((z for l in lex for z in l))
        ns = [numbers(s) for s in ss]
        ents = [entities(s) - qen for s in ss]
        neg = [int(bool(NEGRE.search(s))) for s in ss]
        negq = int(bool(NEGRE.search(q)))
        bm = np.array(d['bm'])
        pos = d['idx']
        flow = np.zeros((5, 5, 8), np.float32)
        row = []
        for i, (text, l) in enumerate(zip(ss, lex)):
            cov = ratios(w, l)
            title = ratios(t, l)
            unique = sum((counts[z] == 1 for z in l & w))
            shared = sum((counts[z] > 1 for z in l & w))
            year = bool(re.search('\\b(?:1[0123456789]|20)\\d\\d\\b', text))
            row.append([bm[i], bm[i] - bm.mean(), bm[i] - bm.max(), float(i == 0), float(pos[i] == 0),
                1 / (1 + pos[i]), (pos[i] + 1) / d['count'], math.log1p(d['lengths'][i]),
                math.log1p(len(text)), math.log1p(len(l)), min(10, len(ents[i])), float(bool(ns[i])),
                float(year), min(8, text.count('.')), float(d['offset'][i] > 0), *cov, *title,
                *ratios(qen, entities(text)), *ratios(qn, ns[i]), neg[i], abs(negq - neg[i]),
                unique / max(1, len(w)), shared / max(1, len(w)),
                float(bool(ns[i])) * int(q.lower().startswith(('how', 'when'))),
                float(bool(ents[i])) * int(q.lower().startswith(('who', 'where', 'which')))])
            for j, b in enumerate(lex):
                if i == j:
                    continue
                entity = ratios(ents[i], ents[j])[2]
                same = ratios(ns[i], ns[j])[2]
                overlap = ratios(l, b)
                shared_need = ratios(w, l & b)[0]
                conflict = float(bool(ns[i] and ns[j] and (not ns[i] & ns[j]))) * int(q.lower().startswith(('when',
                    'how', 'what year')))
                opposition = abs(neg[i] - neg[j])
                support = min(1.0, 0.35 * shared_need + 0.25 * entity + 0.25 * same + 0.3 * overlap[2])
                harm = min(1.0, overlap[2] + 0.6 * conflict + 0.45 * opposition * shared_need)
                flow[i + 1, j + 1] = [support, harm, overlap[2], entity, (pos[j] - pos[i]) / max(1,
                    d['count']), 1 / (1 + abs(pos[j] - pos[i])), overlap[0], overlap[1]]
            flow[0, i + 1] = [1 - cov[0], cov[0], cov[2], 0, 1, 0, cov[0], 0]
            flow[i + 1, 0] = [cov[0], 1 - cov[0], cov[2], 0, -1, 0, 0, cov[0]]
        common = [math.log1p(len(w)), math.log1p(len(t)), negq, *ratios(w, t), math.log1p(d['count']),
            d['mean'], float(n), float(bm[0]), float(bm[0] - bm[min(1, n - 1)]), *coarse(q)]
        placeholder = np.zeros((5, len(common) + len(row[0])), np.float32)
        placeholder[:n + 1, :len(common)] = common
        placeholder[1:n + 1, len(common):] = row
        attr.append(placeholder)
        edges.append(flow)
    return (np.stack(attr), np.stack(edges))


def make(mask, s, x, r, cut, learned=None, variant='raw'):
    s = np.where(mask, s, -10000.0).astype('d')
    mx, gap, ent = simple(s, mask).T
    n = mask.sum(1)
    gap_top = mx - gap
    avg = (s * mask).sum(1) / n
    std = (((s - avg[:, None]) ** 2 * mask).sum(1) / n) ** 0.5
    score = expit(s)
    rel = softmax(s, axis=1)
    guess = s.argmax(1) + 1
    ans = mx >= cut
    maxp = expit(mx)
    logits = np.c_[np.zeros(len(s)), s]
    probs = softmax(logits, axis=1)
    valid = np.c_[np.ones(len(n), bool), mask]
    initial = np.where(ans, guess, 0)
    apos = np.arange(5)[None, :]
    vector = np.stack([s.clip(-30, 30), score, rel, (s - mx[:, None]).clip(-30, 0), ((s - avg[:,
        None]) / std[:, None].clip(0.2)).clip(-4, 4), (s == mx[:, None]).astype(float)], 2)
    vec = np.concatenate([np.zeros((len(s), 1, vector.shape[-1])), vector], 1)
    context = np.c_[mx, gap_top, gap, ent, avg, std, maxp, mx - cut, n]
    shared = np.broadcast_to(context[:, None, :], (len(s), 5, context.shape[1]))
    data = [vec, shared, np.broadcast_to((apos == 0)[..., None], (len(n), 5, 1))]
    if variant != 'brief':
        data.append(x)
    if variant == 'brief':
        r = np.zeros_like(r)
    if learned is not None:
        a = np.asarray(learned['s'])
        null = learned['nu']
        v = softmax(np.c_[null, a], axis=1)
        data.append(np.stack([v, np.c_[null, a].clip(-20, 20), v - v.max(1)[:, None]], axis=2))
        if variant in ['w5', 'stack']:
            if variant == 'w5':
                initial = np.where(a.max(1) >= null, a.argmax(1) + 1, 0)
            probs = v
    result = Inputs(probs.astype('f'), initial.astype(int), np.concatenate(data, 2).astype('f'),
        r.astype('f'), valid)
    return result.check()


def features(rows, scores, cut, learned=None):
    """Build a padded action set from up to four retrieved passages and an abstention."""
    if len(rows) != len(scores) or not rows:
        raise ValueError('Need one score list per question')
    s = np.zeros((len(rows), 4))
    mask = np.zeros_like(s, bool)
    for i, (row, z) in enumerate(zip(rows, scores)):
        if not 1 <= len(z) <= 4 or len(z) != len(row['ss']) or (not np.isfinite(z).all()):
            raise ValueError('Expected one to four scored passages')
        mask[i, :len(z)] = True
        s[i, :len(z)] = z
    x, r = lexical(rows)
    return make(mask, s, x, r, cut, learned, 'raw' if learned is None else 'stack')
