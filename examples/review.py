"""Synthetic CPU exercise for the review head. No scores from the research study."""
import numpy as np
import torch
from evidencefork.passages import features
from evidencefork.review import fit_review, review


def make_batch(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        rows.append(dict(q="When did the gallery open?", title="Gallery",
                         ss=["The gallery opened in 1985.", "Gallery hours vary."],
                         bm=[2.8, 1.4], idx=[0, 1], count=2, lengths=[5, 3],
                         offset=[0, 0], mean=4.0))
    scores = rng.normal(size=(n, 2))
    return features(rows, scores, cut=0.0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    training = make_batch(32, 17)
    quality = np.zeros_like(training.scores)
    quality[:, 1] = 1
    model = fit_review(training, quality, quality, seed=17, epochs=2)
    new = make_batch(4, 29)
    print("Training loss:", model.history)
    print("Initial choices:", new.initial)
    print("Reviewed choices:", review(model, new).choice)
