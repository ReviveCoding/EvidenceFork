import json
from itertools import product
from statistics import mean
from unittest import TestCase

from evidencefork.decisions import ClauseState, Estimate, evaluate_pairs
from evidencefork.planning import certificates, dynamic, fixed, observe, truth_table, verdict
from evidencefork.tools import decide, parse, valid


class TestPlanning(TestCase):
    def test_all_three_variable_rules(self):
        for table in range(256):
            fixed_cost, _ = fixed(table, 0, 0, 3)
            adaptive_cost, _ = dynamic(table, 0, 0, 3)
            self.assertLessEqual(adaptive_cost, fixed_cost)
            for mode, expected in [("R3T", fixed_cost), ("R4S", adaptive_cost)]:
                calls = []
                for world in range(8):
                    k, w, order = observe(table, 0, 0, 3, mode, world)
                    self.assertEqual(verdict(table, k, w, 3), (table >> world) & 1)
                    self.assertEqual(len(order), len(set(order)))
                    calls.append(len(order))
                self.assertEqual(mean(calls), expected)

    def test_certificates(self):
        table = truth_table(3, lambda a, b, c: a and (b or c))
        self.assertEqual(certificates((table,), 7, 7, 3), (3, 5))
        self.assertEqual(certificates((table,), 1, 1, 3), ())
        self.assertEqual(certificates((table, table ^ 255), 7, 7, 3), ())

    def test_sparse_updates(self):
        clauses = [(0, 1), (1, 2), (2, 3)]
        values = dict.fromkeys(range(4))
        state = ClauseState(clauses, values)
        for a, b in product([True, False, None], repeat=2):
            updates = {0: a, 1: b}
            values.update(updates)
            self.assertLessEqual(state.update(updates), 2)
            self.assertEqual(state.states, ClauseState(clauses, values).states)
            self.assertEqual(state.update(updates), 0)

    def test_threshold(self):
        for r, u, p, c in product((.1, .4, .8, .97), (.5, .95, 1), (0, .3, 1), (.1, .7, 1.2)):
            if r <= u:
                est = Estimate(r, u, p, c)
                if abs(est.margin()) > 1e-12:
                    self.assertEqual(est.action() == "execute", est.margin() > 0)
        self.assertEqual(Estimate(1, 1, 0, 0).action(), "execute")
        with self.assertRaises(ValueError):
            Estimate(.8, .3, .5, .2)

    def test_switch_alone_is_insufficient(self):
        result = evaluate_pairs([(1, 2), (1, 1)], [(2, 1), (1, 2)])
        self.assertEqual(result["required_pair_accuracy"], 0)
        self.assertEqual(result["unnecessary_switch_rate"], 1)
        self.assertIsNone(evaluate_pairs([], [])["paired_accuracy"])
        with self.assertRaises(ValueError):
            evaluate_pairs([(1, 1)], [])


class TestToolProposals(TestCase):
    def test_agreement(self):
        proposed = json.dumps([{"name": "fare", "arguments": {"zone": 3}}])
        schema = [{"name": "fare", "parameters": {
            "properties": {"zone": {"type": "integer"}}, "required": ["zone"]}}]
        rows = {k: {"text": proposed, "margin": 0} for k in ("native", "schema", "prompt")}
        out, _ = decide(rows, schema, [{"role": "user", "content": "fare in zone 3"}])
        self.assertEqual(out["factor"], proposed)
        self.assertFalse(valid(parse(proposed.replace("3", "true")), schema))
        self.assertIsNone(parse("invalid"))
