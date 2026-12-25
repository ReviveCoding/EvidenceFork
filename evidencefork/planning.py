'Policy planning on role-ordered masks. Legacy rules can have negative literals.'
from functools import lru_cache
from itertools import permutations, combinations


@lru_cache(8192)
def bits(mask):
    return tuple((i for i in range(mask.bit_length()) if mask >> i & 1))


@lru_cache(262144)
def verdict(f, k, w, n):
    lo = w & k
    a = f >> lo & 1
    free = (1 << n) - 1 ^ k
    t = free
    while t:
        if f >> (lo | t) & 1 != a:
            return None
        t = t - 1 & free
    return a


@lru_cache(131072)
def certificates(fs, k, w, n):
    if not fs:
        return ()

    def decisive(m):
        y = verdict(fs[0], m, w, n)
        return y is not None and all((verdict(f, m, w, n) == y for f in fs[1:]))
    if not decisive(k):
        return ()
    ret = []
    for size in range(k.bit_count() + 1):
        for group in combinations(bits(k), size):
            m = sum((1 << i for i in group))
            if not any((x & m == x for x in ret)) and decisive(m):
                ret.append(m)
    return tuple(ret)


@lru_cache(262144)
def dynamic(f, k, w, n):
    if verdict(f, k, w, n) is not None:
        return (0.0, None)
    return min(((1 + 0.5 * (dynamic(f, k | b, w, n)[0] + dynamic(f, k | b, w | b, n)[0]),
        i) for i in bits((1 << n) - 1 ^ k) for b in [1 << i]))


@lru_cache(262144)
def prefix_live(f, k, w, n, added):
    total = 0
    t = added
    while True:
        total += verdict(f, k | added, w | t, n) is None
        if not t:
            break
        t = t - 1 & added
    return total / (1 << added.bit_count())


@lru_cache(65536)
def fixed(f, k, w, n):

    def expected(order):
        cost = 0.0
        extra = 0
        for i in order:
            cost += prefix_live(f, k, w, n, extra)
            extra |= 1 << i
        return (cost, order)
    return min(map(expected, permutations(bits((1 << n) - 1 ^ k))))


def lookup(f, k, w, n, style):
    unknown = bits((1 << n) - 1 ^ k)
    if not unknown:
        return ()
    if style in ('R0', 'R2', 'R3'):
        return unknown
    if style in ('R3S', 'R3T'):
        return fixed(f, k, w & k, n)[1]
    return (dynamic(f, k, w & k, n)[1],)


def observe(f, k, w, n, style, world):
    todo = ()
    calls = []
    while k != (1 << n) - 1 and (style in ('R0', 'R2') or verdict(f, k, w, n) is None):
        if not todo:
            todo = lookup(f, k, w, n, style)
        i, *todo = todo
        calls.append(i)
        b = 1 << i
        w = w & ~b | world & b
        k |= b
    return (k, w, calls)


def truth_table(n, rule):
    """Pack a Boolean callable with n positional arguments into a truth table."""
    if not 1 <= n <= 8:
        raise ValueError('Use 1 to 8 facts for exhaustive planning')
    return sum((int(bool(rule(*(bool(i & 1 << j) for j in range(n))))) << i for i in range(1 << n)))
