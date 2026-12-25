"""Run the published E4 MiniLM stack on precomputed passage representations."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load
import torch

from . import list_head, passages, review


@torch.inference_mode()
def infer(rows, scores, hidden, directory, seed):
    record = json.loads(Path(__file__).with_name("e4.json").read_bytes())[str(seed)]

    def read(role):
        data = (Path(directory) / f"{role}-{seed}.safetensors").read_bytes()
        if hashlib.sha256(data).hexdigest() != record[role]:
            raise ValueError(f"Unexpected {role} weights for seed {seed}")
        return load(data)

    n = [len(row["ss"]) for row in rows]
    if not n or min(n) < 1 or max(n) > 4 or scores.shape != (sum(n),):
        raise ValueError("Expected one logit per passage and 1 to 4 passages per row")
    if hidden.ndim != 2 or len(hidden) != sum(n):
        raise ValueError("Expected one MiniLM hidden vector per passage")
    ranks = np.split(scores.astype(float), np.cumsum(n)[:-1])
    texts = [(r["q"], r.get("title", ""), r["ss"]) for r in rows]
    data = list_head.bundle(texts, ranks, hidden.astype("f"))
    weights = read("list")
    dims = list_head.dims(data, "null")
    stats = {k: (weights.pop(f"_z.{k}.0"), weights.pop(f"_z.{k}.1")) for k in dims}
    net = list_head.Gate(dims, "null")
    net.load_state_dict(weights, strict=True)
    logits = list_head.use4(net.eval(), list_head.transform(data, stats), "null", np.arange(len(n)))
    inputs = passages.features(rows, ranks, record["cut"], logits)
    weights = read("review")
    norm = tuple(weights.pop(k).numpy() for k in ("_mu", "_sd"))
    head = review.ReviewNet(inputs.attributes.shape[-1], 20, "E4")
    head.load_state_dict(weights, strict=True)
    fit = SimpleNamespace(net=head.eval(), norm=norm, kind="E4", seed=seed, policy=record["policy"])
    return review.review(fit, inputs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--seed", type=int, default=17, choices=[17, 29, 43])
    p.add_argument("--rows", type=Path)
    p.add_argument("--arrays", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.rows is None and args.arrays is None:
        rows = [dict(q="When did the gallery open?", title="Gallery",
                     ss=["The gallery opened in 1985.", "Gallery hours vary."],
                     bm=[2.8, 1.4], idx=[0, 1], count=2, lengths=[5, 3], offset=[0, 0], mean=4.0)]
        scores, hidden = np.array([7.0, 1.0]), np.zeros((2, 384), dtype="f")
    elif args.rows and args.arrays:
        rows = [json.loads(s) for s in args.rows.read_text(encoding="utf-8").splitlines()]
        with np.load(args.arrays, allow_pickle=False) as a:
            scores, hidden = a["s"], a["h"]
    else:
        p.error("Supply both --rows and --arrays")
    out = infer(rows, scores, hidden, args.weights, args.seed)
    for row, choice, confidence in zip(rows, out.choice, out.confidence):
        print(json.dumps(dict(selected=row["idx"][choice-1] if choice else -1,
                              confidence=float(confidence))))


if __name__ == "__main__":
    main()
