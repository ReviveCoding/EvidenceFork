'Conditional dialogue decisions. Classes are Yes, No, More and Irrelevant, in order.'
import re, unicodedata
from functools import lru_cache
from collections import Counter
import numpy as np
from scipy.special import expit, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


def check(condition, message):
    if not condition:
        raise ValueError(message)
NH = 7


def collapse(x):
    return ' '.join(unicodedata.normalize('NFKC', x).replace('’', "'").split())
STOP = set("the a an and of to i i'm my me mine myself we us our you your yours yourself are is does did do was were has had am it if for on at in by who what why which how can could would should may when that this these those there i'm you're they their them he she his her from into have someone be any following as apply eligible eligibility a or also but no yes need get".split())


def stem(w):
    if len(w) >= 5 and w.endswith('ies'):
        return w[:-3] + 'y'
    if len(w) >= 5 and w.endswith('es') and (w[-3] in 'sxz'):
        return w[:-2]
    if len(w) >= 4 and w.endswith('s') and (w[-2] not in 'ius'):
        w = w[:-1]
    if len(w) >= 6 and w.endswith('ing'):
        w = w[:-3]
    if len(w) >= 5 and w.endswith('ed'):
        w = w[:-2]
    if w.endswith('e') and len(w) > 4:
        w = w[:-1]
    return w


@lru_cache(maxsize=35000)
def words(s):
    return frozenset((stem(w) for w in re.findall("\\w+(?:'\\w+)?",
        collapse(s).casefold()) if w not in STOP))


def sim(a, b):
    return 2 * len(a & b) / max(len(a) + len(b), 1)
CLAUSE = re.compile('(?:\\r?\\n)+|(?:\\s+|^)[•*]\\s+|(?<=[;:!?])\\s+|(?<!\\d)\\.\\s+(?=[A-Z])|,\\s+(?=(?:then|you|it|your|they|we|there|the|a)\\b)|\\s+(?=(?:(?:but )?(?:only )?if|unless|except (?:if|when)|provided (?:that|you)|as long as|when)\\b)',
    re.I)
HEADER = re.compile('^(?:\\W*(?:\\d+|[a-z])[\\.\\)]\\s+|[\\s\\W_]+)', re.I)
INTRO = re.compile('^(?:(?:and|but|or)\\s+)?(?:if|only if|when|as long as|provided|unless|except|where|once|after|before|while|until|in case)\\b',
    re.I)
EXCEPTION = re.compile('^(?:(?:and|but|or)\\s+)?(?:unless|except|until|other than|excluding|without)\\b',
    re.I)
MODAL = re.compile("\\b(?:can|cannot|must|may|can['’]t|won['’]t|should|might|could|will|need|eligible|ineligible|entitled|qualif\\w*|exempt\\w*|allow\\w*|requir\\w*|pay|liable|register|obliged|permitted|prohibited|refus\\w*)\\b",
    re.I)
NEG = re.compile("\\b(?:not|no|never|cannot|neither|nor|ineligible|disqualif\\w*|inapplicable|unable|fail(?:s|ed)? to|prohibit\\w*|forbid\\w*|disallow\\w*|denied|refuse\\w*|exclud\\w*|cease\\w*|without)\\b|n['’]t\\b",
    re.I)
FREE = re.compile('\\b(?:exempt\\w*|waiv\\w*|free of charge|at no cost|free|relie[fs]\\w*|avoid\\w*)\\b',
    re.I)
PAY = re.compile('\\b(?:pay\\w*|cost\\w*|fee\\w*|charge\\w*|liable|tax\\w*|need|must|require\\w*)\\b', re.I)
ANY = re.compile('\\b(?:any(?: one)? of|either|at least one|or|one of (?:these|the)|any (?:one|condition))\\b',
    re.I)
ALL = re.compile('\\b(?:every|all(?: of)?|both|each|meet (?:these|the)|following (?:conditions|criteria|rules)|must (?:also|have|be|meet))\\b',
    re.I)
LOW = re.compile('\\b(?:less|fewer|below|under|younger|before|at most|no more than|up to|until|earlier|at or below|or (?:less|younger|lower|under))\\b|[<≤]',
    re.I)
HIGH = re.compile('\\b(?:more|greater|above|over|older|after|at least|no less than|since|later|at or above|or (?:more|older|higher|over))\\b|[>≥]',
    re.I)
DIGITS = re.compile('\\d+(?:\\.\\d+)?')
SUBJECT = re.compile('\\b(?:you|your|they|their|he|she|applicant|applicants|anyone|someone|it)\\b', re.I)
OPPOSE = re.compile('\\b(?:otherwise|however|instead|despite|but|alternatively|except|unless)\\b', re.I)
NEUTRAL = re.compile('\\b(?:no (?:more|less|later|earlier) than|not (?:more|less) than|not only)\\b', re.I)


@lru_cache(maxsize=40000)
def facts(text):
    text = collapse(text)
    s = HEADER.sub('', text)
    neg = len(NEG.findall(NEUTRAL.sub('', s))) % 2
    rev = bool(EXCEPTION.match(s))
    if rev and re.match('^without\\b', s, re.I):
        neg ^= 1
    low = bool(LOW.search(s))
    high = bool(HIGH.search(s))
    digits = frozenset(DIGITS.findall(s.replace(',', '')))
    return dict(body=words(s), neg=neg, rev=int(rev), cue=int(INTRO.match(s) is not None),
        modal=int(bool(MODAL.search(s))), subject=int(bool(SUBJECT.search(s))),
        heading=int(s.endswith(':')), any=int(bool(ANY.search(s))), all=int(bool(ALL.search(s))),
        free=int(bool(FREE.search(s))), pay=int(bool(PAY.search(s))),
        adverse=int(bool(OPPOSE.search(s))), direction=int(high) - int(low), digits=digits)


def relation(a, b):
    neg = a['neg'] ^ b['neg']
    amount = int(bool(a['digits'] & b['digits']) and a['direction'] * b['direction'] == -1)
    free = int(a['free'] != b['free'] and (a['free'] and b['pay'] or (b['free'] and a['pay'])))
    return (1 - 2 * (neg ^ amount ^ free), neg, amount, free)


@lru_cache(maxsize=8000)
def pieces(rule):
    parts = [v.strip().strip('#*•- ') for v in CLAUSE.split(rule)]
    parts = [s for s in parts if s]
    if not parts:
        parts = ['.']
    if len(parts) > 24:
        parts = parts[:23] + [' '.join(parts[23:])]
    return tuple((facts(t) for t in parts))


def rank_point(v, head, main):
    a, b = (v['body'], head['body'])
    return 0.55 * sim(a, b) + 0.35 * sim(a - main, b - main) + 0.1 * int(bool(v['digits'] & head['digits']))


@lru_cache(maxsize=8000)
def layout(rule, question):
    units = pieces(rule)
    q = facts(question)
    raw = facts(rule)
    scores = [sim(z['body'],
        q['body']) + 0.32 * z['modal'] + 0.08 * z['subject'] - 0.32 * z['cue'] - 0.18 * z['rev'] for z in units]
    winner = max(range(len(scores)), key=scores.__getitem__)
    conclusion = units[winner]
    cond = [j for j,
        b in enumerate(units) if (j != winner or b['cue']) and bool(b['body'] - q['body']) and (not b['heading'])]
    if not cond:
        cond = list(range(len(units)))
    branch = relation(conclusion, q)
    return (units, raw, q, cond, winner, branch, scores[winner])


def describe(x):
    r, q, s, h = x
    units, rule, question, cond, head, branch, score = layout(r, q)
    reply = h[-NH:]
    root = units[head]
    mode = int(rule['any']) - int(rule['all'])
    scene = facts(s)
    sc = {j: rank_point(scene, units[j], question['body']) for j in cond}
    links = {}
    conflicts = 0
    unmapped = 0
    latest = [0.0] * 20
    for k, (utterance, answer) in enumerate(reply):
        ask = facts(utterance)
        sign = {'yes': 1, 'no': -1}.get(answer.strip().casefold(), 0)
        values = [rank_point(ask, units[j], question['body']) for j in cond]
        best = max(range(len(cond)), key=values.__getitem__)
        quality = values[best]
        gap = quality - (sorted(values)[-2] if len(values) > 1 else 0.0)
        j = cond[best]
        a = units[j]
        orient = relation(ask, a)
        agree = orient[0] * (1 - 2 * a['rev'])
        effect = sign * agree
        seen = j in links
        alt = int(seen and links[j] != effect)
        mapped = int(quality >= 0.2 and bool(sign))
        conflict = alt * mapped
        if mapped:
            links[j] = effect
            conflicts += conflict
        else:
            unmapped += 1
        latest = [quality, gap, mapped, j - head, len(units) - 1 - j, int(seen), conflict, *orient,
            a['rev'], a['cue'], a['adverse'], effect, agree * branch[0], effect * branch[0],
            int(j in links and len(links) > 1), sc[j], sim(root['body'], ask['body'])]
    known = list(links.values())
    pending = [j for j in cond if j not in links]
    yes = known.count(1)
    no = known.count(-1)
    unk = len(pending)
    disj = 1 if yes else 0 if unk else -1
    conj = -1 if no else 0 if unk else 1
    mask = disj if mode > 0 else conj if mode < 0 else 0
    feats = [len(units), len(cond), head, len(units) - 1 - head, score, *branch, root['rev'],
        root['cue'], root['neg'], root['heading'], root['free'], root['pay'], root['modal'],
        question['free'], question['pay'], question['neg'], mode, rule['any'], rule['all'],
        rule['adverse'], sum((t['cue'] for t in units)), sum((t['rev'] for t in units)),
        sum((t['neg'] for t in units)), *latest, len(links), unmapped, conflicts, yes, no, yes - no,
        unk, int(yes > 0 and no > 0), unk / max(1, len(cond)),
        sum((units[i]['cue'] or units[i]['rev'] for i in pending)),
        sum((units[i]['digits'] != frozenset() for i in pending)), sum((j < head for j in pending)),
        sum((j > head for j in pending)), max((sc[j] for j in pending), default=0.0),
        sum((sc[j] < 0.2 for j in pending)), sum((sc[j] >= 0.4 for j in pending)),
        int(unk > 0 and (not known)), disj, conj, mask, int(conj != disj), disj * branch[0],
        conj * branch[0], mask * branch[0], int(unk > 0 and no == 0), int(unk > 0 and yes == 0)]
    return np.asarray(feats, dtype=np.float32)


def batch(xs):
    x = np.stack([describe(row) for row in xs])
    if not np.isfinite(x).all():
        raise ValueError('nonfinite context descriptors')
    return x


def quality(p):
    check(np.isfinite(p).all() and np.allclose(p.sum(1), 1.0), 'invalid probabilities')
    return p
LAYOUT = {'E': ['relevance', 'sufficiency', 'yes_vs_no'], 'G': ['relevance', 'other', 'more_vs_no'],
    'D': ['joint']}


def select(kind, y):
    full = np.ones(y.shape, bool)
    return {'relevance': (full, y != 3), 'sufficiency': (y != 3, y < 2), 'yes_vs_no': (y < 2, y == 0),
        'other': (y != 3, (y == 1) | (y == 2)), 'more_vs_no': ((y == 1) | (y == 2), y == 2),
        'joint': (full, y)}[kind]


def fuse(head, scores):
    if head == 'D':
        check(scores[0].shape[1] == 4, 'D4 output')
        return quality(softmax(scores[0], axis=1))
    p, q, r = expit(np.column_stack(scores)).T
    if head == 'E':
        cols = [p * q * r, p * q * (1 - r), p * (1 - q), 1 - p]
    elif head == 'G':
        cols = [p * (1 - q), p * q * (1 - r), p * q * r, 1 - p]
    else:
        raise ValueError(head)
    return quality(np.column_stack(cols))


def params(fit, kind):
    params = dict(fit)
    params['max_iter'] = params.pop('units') * (3 if kind == 'joint' else 4)
    return params


class DialogueClassifier:
    """Histogram trees on caller features. Append batch(rows) for the 72 rule features."""

    def __init__(self, head='E', seed=17, units=12, **kwargs):
        self.head = head
        self.seed = seed
        self.options = dict(units=units, **kwargs)

    def fit(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y, dtype=int)
        check(y.shape == (len(x),) and set(y) == set(range(4)), 'training requires all four classes')
        freq = np.bincount(y)
        weights = len(y) / (4 * freq[y])
        self.trees = []
        with threadpool_limits(limits=1):
            for node in LAYOUT[self.head]:
                mask, t = select(node, y)
                model = HistGradientBoostingClassifier(early_stopping=False, random_state=self.seed,
                    **params(self.options, node))
                self.trees.append(model.fit(x[mask], t[mask].astype(int), sample_weight=weights[mask]))
        return self

    def predict_proba(self, x):
        with threadpool_limits(limits=1):
            return fuse(self.head, [t.decision_function(x) for t in self.trees])
