"""Inference from frozen TANDA scores or the encoded ShARC feature matrix."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load
import torch

from . import answer, dialogue


def read(directory, name, digest):
    data = (Path(directory) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected model digest for {name}")
    return data


def record(seed):
    return json.loads(Path(__file__).with_name("e3.json").read_bytes())[str(seed)]


@torch.inference_mode()
def wikiqa(rows, scores, hidden, directory, seed):
    info = record(seed)
    if not rows or len(scores) != len(rows) or any(
        not len(r[2]) or len(r[2]) != len(s) for r, s in zip(rows, scores)
    ):
        raise ValueError("Expected a nonempty score list per question")
    if hidden.shape != (sum(map(len, scores)), 1024) or not np.isfinite(hidden).all():
        raise ValueError("Expected 1024 features per sentence")
    state = load(read(directory, f"wikiqa-{seed}.safetensors", info["wikiqa"]))
    norm = {k: (state.pop("mean." + k), state.pop("sd." + k)) for k in ("qh", "query")}
    net = answer.Agreement({k: len(v[0]) for k, v in norm.items()}, "Etarget")
    net.load_state_dict({k.removeprefix("net."): v for k, v in state.items()}, strict=True)
    data = answer.inputs(answer.prepare(rows, scores, hidden.astype("f")), "Etarget")
    x = answer.transform(data, norm)
    net.eval()
    chunks = [net(x, np.arange(i, min(i+128, len(rows)))) for i in range(0, len(rows), 128)]
    logp = torch.cat([v[2] for v in chunks]).numpy()
    probability = torch.cat([v[3] for v in chunks]).numpy()
    return logp.astype(float) >= info["cut"], probability


def tree_score(state, x):
    if x.shape[1] != int(state["dim"].item()):
        raise ValueError("Feature width mismatch")
    score = np.full(len(x), state["base"].item(), dtype=float)
    for tree in state["nodes"]:
        node = np.zeros(len(x), int)
        active = np.arange(len(x))
        for _ in range(len(tree) + 1):
            rows = tree[node[active]]
            internal = rows[:, 0] >= 0
            if not internal.any():
                break
            active = active[internal]
            rows = rows[internal]
            left = x[active, rows[:, 0].astype(int)] <= rows[:, 1]
            node[active] = np.where(left, rows[:, 2], rows[:, 3]).astype(int)
        else:
            raise ValueError("Tree contains a cycle")
        score += tree[node, 4]
    return score


def sharc(x, directory, seed):
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or not len(x) or x.shape[1] != 486 or not np.isfinite(x).all():
        raise ValueError("Expected a finite N by 486 matrix")
    hashes = record(seed)["sharc"]
    scores = []
    for kind in dialogue.LAYOUT["E"]:
        raw = read(directory, f"sharc-{seed}-{kind}.npz", hashes[kind])
        with np.load(io.BytesIO(raw), allow_pickle=False) as weights:
            scores.append(tree_score(weights, x))
    return dialogue.fuse("E", scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--seed", type=int, default=17, choices=(17, 29, 43))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--wikiqa", type=Path)
    group.add_argument("--sharc", type=Path)
    p.add_argument("--hidden", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if bool(args.wikiqa) != bool(args.hidden):
        p.error("Supply --wikiqa and --hidden together")
    if not args.sharc:
        if args.wikiqa:
            obj = [json.loads(s) for s in args.wikiqa.read_text(encoding="utf-8").splitlines()]
            rows = [(r["question"], r["title"], r["sentences"]) for r in obj]
            scores = [r["scores"] for r in obj]
            hidden = np.load(args.hidden, allow_pickle=False)
        else:
            rows = [("When did the gallery open?", "Gallery", ["It opened in 1985.", "Hours vary."])]
            scores, hidden = [[0.9, -0.4]], np.zeros((2, 1024), np.float32)
        take, prob = wikiqa(rows, scores, hidden, args.weights, args.seed)
        for ok, value, s in zip(take, prob, scores):
            print(json.dumps(dict(sentence=int(np.argmax(s)) if ok else -1, probability=float(value))))
    if not args.wikiqa:
        x = np.load(args.sharc, allow_pickle=False) if args.sharc else np.zeros((1, 486))
        for row in sharc(x, args.weights, args.seed):
            print(json.dumps(dict(label=["Yes", "No", "More", "Irrelevant"][row.argmax()],
                                  probability=row.tolist())))


if __name__ == "__main__":
    main()
