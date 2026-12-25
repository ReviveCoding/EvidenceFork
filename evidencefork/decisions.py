"""Decision boundaries and counterfactual pairs for the three-action study."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Estimate:
    ready: float
    possible: float
    positive: float
    query_cost: float

    def __post_init__(self):
        if not 0 <= self.ready <= self.possible <= 1 or not 0 <= self.positive <= 1:
            raise ValueError("Expected nested state probabilities and a response probability")
        if not isfinite(self.query_cost) or self.query_cost < 0:
            raise ValueError("Invalid query cost")

    def losses(self):
        r = self.ready
        return {
            "execute": 4 * (1 - r),
            "hold": r + self.positive * (self.possible - r),
            "query": self.query_cost,
        }

    def action(self):
        """Break equal losses in the order execute, hold, query."""
        losses = self.losses()
        return min(losses, key=losses.get)

    def execution_threshold(self):
        p = self.positive
        return max(1 - self.query_cost / 4, (4 - p * self.possible) / (5 - p))

    def margin(self):
        return self.ready - self.execution_threshold()


def evaluate_pairs(expected, observed):
    """Report counts separately when a denominator is zero."""
    pairs = correct = required = both = unnecessary = 0
    for (a, b), (x, y) in zip(expected, observed, strict=True):
        pairs += 1
        correct += int((a, b) == (x, y))
        if a != b:
            required += 1
            both += int((a, b) == (x, y))
        else:
            unnecessary += int(x != y)
    return {
        "pairs": pairs,
        "paired_accuracy": correct / pairs if pairs else None,
        "required": required,
        "required_pair_accuracy": both / required if required else None,
        "invariant": pairs - required,
        "unnecessary_switch_rate": unnecessary / (pairs - required) if pairs > required else None,
    }


class ClauseState:
    """Incremental conjunctions of facts whose values are True, False or unknown (None)."""

    def __init__(self, clauses, values):
        self._clauses = tuple(tuple(c) for c in clauses)
        self._values = dict(values)
        self._affected = {fact: set() for fact in self._values}
        for i, clause in enumerate(self._clauses):
            for fact in clause:
                self._affected[fact].add(i)
        self._states = [self._evaluate(i) for i in range(len(self._clauses))]

    def _evaluate(self, i):
        values = [self._values[f] for f in self._clauses[i]]
        if False in values:
            return False
        return None if None in values else True

    @property
    def states(self):
        return tuple(self._states)

    def update(self, changes):
        """Revisit each affected clause once and return the number checked."""
        if set(changes) - self._values.keys():
            raise KeyError("New facts require a new dependency index")
        touched = set()
        for key, value in changes.items():
            if value != self._values[key]:
                touched.update(self._affected[key])
                self._values[key] = value
        for i in touched:
            self._states[i] = self._evaluate(i)
        return len(touched)
