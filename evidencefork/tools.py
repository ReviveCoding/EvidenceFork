'Fixed function/argument diagnostics on model outputs. No invocation of any tool.'
import re, json, collections
ARMS = ['native', 'prompt', 'schema', 'validator', 'vote', 'factor']
STOP = set('what can is the this any me my it on to a by of from please and i have for could would how get do are with as at an be in or you help there tell list find provide if some that want use all into will'.split())


def terms(s):
    s = re.sub('([a-z])([A-Z])', '\\1 \\2', str(s)).casefold()
    return {w[:-1] if len(w) > 4 and w.endswith('s') else w for w in re.findall('[\\w]+', s.replace('_',
        ' ')) if w not in STOP}


def parse(txt):
    if not isinstance(txt, str):
        return None
    try:
        obj = json.loads(txt.replace(chr(96) * 3, ''))
        if type(obj) != list:
            return None
        if not all((type(u) == dict and type(u.get('name')) == str and (type(u.get('arguments')) == dict) for u in obj)):
            return None
        return obj
    except (ValueError, RecursionError):
        return None


def normalize(items):
    return json.dumps(items, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def typename(x, d):
    if type(d) != dict:
        return True
    t = d.get('type')
    checks = {'string': (str,), 'integer': (int,), 'float': (int, float), 'number': (int, float),
        'boolean': (bool,), 'dict': (dict,), 'array': (list,), 'tuple': (list,), 'object': (dict,),
        'list': (list,)}
    if type(t) == str and t in checks and (type(x) not in checks[t]):
        return False
    if type(d.get('enum')) == list and d['enum'] and (x not in d['enum']):
        return False
    if type(x) == list and 'items' in d:
        return all((typename(v, d['items']) for v in x))
    return True


def valid(items, tools):
    if not items:
        return False
    by = {t['name']: t for t in tools}
    for u in items:
        if u['name'] not in by:
            return False
        spec = by[u['name']]['parameters']
        args = u['arguments']
        declared = spec.get('properties', {})
        if not set(spec.get('required', [])) <= set(args) <= set(declared):
            return False
        if any((not typename(v, declared[k]) for k, v in args.items())):
            return False
    return True


def facts(x):
    if type(x) == dict:
        return [s for v in x.values() for s in facts(v)]
    if type(x) == list:
        return [s for v in x for s in facts(v)]
    if x is None or type(x) == bool:
        return []
    return [str(x)]


def support(items, tools, q):
    by = {d['name']: d for d in tools}
    lex = terms(q)
    fn = []
    args = []
    for u in items:
        t = by[u['name']]
        vs = u['arguments']
        words = terms(t['name'] + ' ' + str(t.get('description', '')) + ' ' + ' '.join(vs))
        fn.append(min(1.0, len(words & lex) / max(1, min(4, len(lex), len(words)))))
        for k, v in vs.items():
            prop = t['parameters']['properties'][k]
            for fact in facts(v):
                if not fact:
                    continue
                direct = fact.casefold() in q.casefold()
                supported = terms(fact)
                soft = len(supported & lex) / max(1, len(supported))
                normal = isinstance(prop, dict) and ('enum' in prop or str(prop.get('default')) == fact)
                args.append(1.0 if direct else max(soft, 0.5 if normal else 0.0))
    return (min(fn), sum(args) / len(args) if args else 1.0)


def names(items):
    return tuple(sorted((a['name'] for a in items))) if items else ()


def decide(rows, tools, msgs):
    plain = {a: rows[a]['text'] for a in ['native', 'prompt', 'schema']}
    out = plain.copy()
    pool = {a: parse(z) for a, z in plain.items()}
    good = {a: valid(z, tools) for a, z in pool.items()}
    query = ' '.join((str(m.get('content', '')) for m in msgs if m.get('role') in ['user', 'system']))
    margin = rows['prompt']['margin']
    out['validator'] = plain['schema'] if good['schema'] and margin >= -1 else '[]'
    signals = {a: normalize(z if good[a] else []) for a, z in pool.items()}
    freqs = collections.Counter(signals.values())
    majority = max(['native', 'schema', 'prompt'], key=lambda a: freqs[signals[a]])
    out['vote'] = plain[majority] if good[majority] and freqs[signals[majority]] >= 2 else '[]'
    weights = {'native': 0.5, 'schema': 0.25, 'prompt': 0.25}
    p = sum((w for a, w in weights.items() if good[a]))

    def confidence(a):
        if not good[a]:
            return (0.0, 0.0, 0.0, 0.0)
        v = pool[a]
        same = sum((w for k, w in weights.items() if good[k] and names(pool[k]) == names(v)))
        exact = sum((w for k, w in weights.items() if good[k] and signals[k] == signals[a]))
        lexical, ground = support(v, tools, query)
        relevance = 0.55 * same + 0.25 * p + 0.2 * lexical
        sufficient = 0.5 * exact + 0.5 * ground
        return (relevance * sufficient, relevance, sufficient, ground)
    detail = {a: confidence(a) for a in plain}
    win = max(['native', 'schema', 'prompt'], key=lambda a: detail[a][0])
    score, r, s, raw = detail[win]
    out['factor'] = plain[win] if r >= 0.44 and s >= 0.37 and (score >= 0.26) else '[]'
    return (out, dict(valid=good, call_support=p, selected=win, relevance=r, sufficiency=s,
        product=score, grounding=raw))
