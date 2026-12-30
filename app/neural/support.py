"""Independent evidence for accompaniment partials from non-target heads."""

import torch
from torch.nn import functional as F

from app.neural.mega import STEMS

FAMILIES = {
    "strings": "strings bowed_strings violin viola cello double-bass",
    "percussion": "drums percussion snare kick hh congas timpani tambourine toms triangle bells marimba glockenspiel",
    "keys": "keys digital-piano piano harpsichord organ accordion synth",
    "guitar": "guitar acoustic-guitar electric-guitar dobro ukulele banjo mandolin sitar harp",
    "wind": "wind woodwind brass oboe flute clarinet bassoon harmonica saxophone french-horn trombone trumpet tuba",
}


def background_heads(ids):
    target = {STEMS[i] for i in ids}
    return [STEMS.index(k) for k, group in FAMILIES.items() if target.isdisjoint(group.split())][:4]


def backing(residual, preds, ids, window):
    """Keep the best local explanation of the residual. Family outputs
    overlap. A head that copies the solo must not be added to the backing.
    """

    def stft(x):
        return torch.stft(x.T, 2048, 512, window=window, return_complex=True)

    def power(z):
        p = z.abs().square().mean(dim=0)
        return F.avg_pool2d(p[None], (3, 5), 1, (1, 2))[0]

    r = stft(residual)
    total = power(r)
    cost = total
    best = torch.zeros_like(r)
    for i in ids:
        h = stft(preds[i])
        error = power(r - h)
        better = error < cost
        best = torch.where(better, h, best)
        cost = torch.minimum(cost, error)
    confidence = ((total - cost) / (total + 1.0e-8)).clamp(0, 1)
    evidence = best * (confidence * 3.0).clamp(0, 1)
    return torch.istft(evidence, 2048, 512, window=window, length=len(residual)).T.contiguous()
