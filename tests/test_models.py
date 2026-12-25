from importlib.util import find_spec
from unittest import TestCase, skipUnless

NUMERIC = all(find_spec(pkg) is not None for pkg in ("numpy", "scipy", "sklearn", "threadpoolctl"))
NEURAL = NUMERIC and find_spec("torch") is not None

if NUMERIC:
    import numpy as np
    from evidencefork import dialogue, purchase
if NEURAL:
    import torch
    from evidencefork import answer, hierarchy, passages, review


@skipUnless(NUMERIC, "Install the models extra")
class TestNumeric(TestCase):
    def test_purchase(self):
        rule = ((0, 1), (2, 3))
        env = purchase.value_tree(rule, [.5] * 4, [.05] * 4)
        stop, _, _, exact, _, _ = env
        self.assertLess(exact((-1,) * 4), stop((-1,) * 4))
        self.assertEqual(exact((1, 1, -1, -1)), 0.)

    def test_dialogue(self):
        rows = [["You can enter if you have a ticket.", "Can I enter?", "",
                 [["Do you have a ticket?", reply]]] for reply in ("Yes", "No")]
        x = dialogue.batch(rows)
        self.assertEqual(x.shape, (2, 72))
        self.assertFalse(np.array_equal(x[0], x[1]))
        rng = np.random.default_rng(17)
        data = rng.normal(size=(96, 5))
        y = np.arange(len(data)) % 4
        for kind in "EGD":
            clf = dialogue.DialogueClassifier(kind, units=1).fit(data, y)
            np.testing.assert_allclose(clf.predict_proba(data).sum(1), 1.)


@skipUnless(NEURAL, "Install the models extra")
class TestModels(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_branches(self):
        torch.manual_seed(17)
        z = torch.randn(128, 3, dtype=torch.float64, requires_grad=True)
        y = torch.arange(128) % 4
        p = hierarchy.log_probs(z, "conditional")
        loss = hierarchy.masked_nll(z, y)
        torch.testing.assert_close(loss, -p[torch.arange(128), y])
        torch.testing.assert_close(hierarchy.inverse(p.exp()), z)
        loss.sum().backward()
        self.assertTrue((z.grad[y == 3, 1:] == 0).all())

    def test_answer_head(self):
        rows = [("Which gate?", "Depot", ["Gate A", "Gate B"])] * 6
        scores = [[.3, .7]] * len(rows)
        h = np.zeros((12, 8), np.float32)
        for mode in ("Etarget", "Dtarget"):
            fit = answer.fit_answer(rows, scores, h, scores, [0, 1, 2] * 2, epochs=1, mode=mode)
            p = answer.predict_answer(fit, rows, scores, h)
            np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)

    def test_passage_model(self):
        docs = ["A new bridge opened in 2012.", "A ferry crosses the lake."]
        q = "When did the bridge open?"
        bm, _, _ = passages.bm25(q, docs)
        rows = [dict(q=q, title="Bridge", ss=docs, bm=bm, idx=[0, 1], count=2,
                     lengths=[6, 5], offset=[0, 0], mean=5.5)] * 8
        list_scores = {"s": np.tile([2., 1., -1e4, -1e4], (8, 1)), "nu": np.zeros(8)}
        x = passages.features(rows, [[2., 1.]] * 8, .1, list_scores)
        y = (np.arange(5)[None, :] == x.initial[:, None]).astype(float)
        fit = review.fit_review(x, y, y, epochs=1)
        self.assertEqual(fit.params, 14551)
        self.assertTrue(np.isfinite(fit.history).all())
        np.testing.assert_array_equal(review.review(fit, x, enabled=False).choice, x.initial)
        perm = np.tile(np.arange(4, -1, -1), (8, 1))
        left = review.predict(fit, x)["gain"]
        right = review.predict(fit, x.permute(perm))["gain"]
        np.testing.assert_allclose(left, right[:, ::-1], atol=1e-5)
        with self.assertRaises(ValueError):
            review.checked(dict(**x.as_dict(), truth=y))

    def test_no_valid_action(self):
        z = np.zeros
        x = review.Inputs(z((1, 2)), np.array([-1]), z((1, 2, 4)), z((1, 2, 2, 8)), z((1, 2), bool))
        self.assertEqual(review.restore(x).choice[0], -1)
