'Log probabilities and a masked loss for four-way decisions.'
import torch
import torch.nn.functional as F


def check(condition, message):
    if not condition:
        raise ValueError(message)


def log_probs(z, mode):
    if mode == 'direct':
        check(z.shape[-1] == 4, 'four scores required')
        return F.log_softmax(z, dim=-1)
    check(z.shape[-1] == 3, 'three branch scores required')
    a, b, c = z.unbind(-1)
    if mode == 'general':
        return F.log_softmax(F.pad(z, (0, 1)), dim=-1)
    if mode == 'coupled':
        return F.log_softmax(torch.stack([a + b + c, a + b, a, torch.zeros_like(a)], dim=-1), dim=-1)
    check(mode == 'conditional', 'head geometry')
    p, q, y = F.logsigmoid(z).unbind(-1)
    pi, qi, yi = F.logsigmoid(-z).unbind(-1)
    return torch.stack([p + q + y, p + q + yi, p + qi, pi], dim=-1)


def masked_nll(z, t):
    valid = t != 3
    known = t < 2
    yes = t == 0
    labels = torch.stack([valid, known, yes], 1).to(z.dtype)
    mask = torch.stack([torch.ones_like(valid), valid, known], 1).to(z.dtype)
    return (F.binary_cross_entropy_with_logits(z, labels, reduction='none') * mask).sum(1)


def inverse(p):
    check((p > 0).all() and torch.allclose(p.sum(1), torch.ones_like(p[:, 0])),
        'interior probabilities required')
    return torch.stack([p[:, :3].sum(1).log() - p[:, 3].log(), p[:, :2].sum(1).log() - p[:, 2].log(),
        p[:, 0].log() - p[:, 1].log()], dim=1)
