"""Pitch-normalized source evidence for an explicit timbre reference."""

import numpy as np
from scipy import ndimage as nd

from app import dsp


def clip(x):
    return np.clip(x, 0.0, 1.0)


def evidence(mag, bins):
    """Look for pitched, moving upper partials, including high harmonic orders."""
    row = np.arange(len(mag))[:, None, None]
    orders = np.arange(1, 33)
    grid = bins[:, :, None] * orders
    ix = np.minimum(np.rint(grid).astype(int), mag.shape[1] - 1)
    top = nd.maximum_filter1d(mag, 7, axis=1)
    level = top[row, ix]
    local = nd.uniform_filter1d(mag, 31, axis=1)[row, ix]
    valid = grid < mag.shape[1] - 1
    level *= valid

    def norm(a):
        return np.sqrt((a * a).sum(-1) + 1.0e-8)

    f = grid * (dsp.SR / dsp.FFT)
    # Absolute resonance regions supplement the normalized harmonic envelope.
    # A lower fundamental has more partials inside a given resonance.
    upper = (f > 4200) & (f < 13000) & (orders >= 3)
    low = norm(level[:, :, :3])
    high = norm(level * upper)
    bright = high / low
    contrast = high / norm(local * upper)
    root = level[:, :, 0] / low
    half = top[row[:, :, 0], np.rint(bins * 0.5).astype(int)] / low
    sparse = norm(level[:, :, 3:8]) / low
    return np.stack([bright, contrast, root, half, sparse], axis=2).astype("f")


def tonal(ref):
    # A sparse, fundamental-led portrait. It remains usable after a register shift.
    return ref is not None and ref.source != "auto" and np.median(ref.features[:, 0]) > 0.80


def adapt(obs, raw):
    """Allow stronger H2/H3 in a lower register, retaining spectral selectivity.

    Also recognize a thin fundamental with few high harmonics. A continuous
    diffuse noise band alone is weak evidence, even if its energy is high.
    """
    bright, contrast, fund, sub, body = obs.colour.transpose(2, 0, 1)
    separate = clip((contrast - 1.95) / 1.25)
    resonance = clip((bright - 0.016) * 20) * separate
    clear = clip((fund - 0.63) * 4.0) * clip((0.44 - body) * 4.0)
    sparse = clip((0.21 - body) * 7.0) * clip((fund - 0.81) * 6.0)
    simple = clip((raw + 0.04) * 1.15) * clip((contrast - 1.65) * 1.4)
    harmonic = np.maximum(resonance, 0.75 * separate * sparse)
    # A single stationary orchestral overtone can resemble the portrait.
    # For ambiguous spectra require pitch motion or very close shape agreement.
    lag = np.maximum(0, np.arange(len(raw)) - 3)
    step = 1200 * np.abs(np.log2(obs.pitch[:, :, None] / obs.pitch[lag, None, :]))
    motion = clip((step.min(2) - 1.6) / 7)
    anchor = clip((raw - 0.70) * 4.5) * clip((fund - 0.86) * 10) * clip((0.10 - body) * 14)
    anchor *= np.maximum(motion, clip((0.025 - body) * 65))
    related = np.maximum(np.maximum(harmonic * clear, simple), anchor)
    # Local max over plausible notes, then smooth in time, not in pitch.
    # This permits a register change within a phrase without activating a
    # whole orchestral interlude when one overtone happens to fit.
    support = clip((obs.share - 0.29) * 2.9) * clip((obs.salience - 0.44) * 3.3)
    exposed = clip((raw - 0.53) * 2.7) * clip((obs.share - 0.16) * 4.0) * clip((contrast - 1.8) * 1.5)
    # Sharp upper resonances can identify a quiet lower note with a
    # louder second harmonic, particularly during a register change.
    voiced = clip((contrast - 2.4) * 0.87) * clip((bright - 0.04) * 16) * clip((fund - 0.36) * 3.2)
    voiced *= clip((obs.share - 0.45) * 3.2) * clip((0.45 - body) * 5.0)
    evidence = np.maximum(np.maximum(related * support, 0.90 * exposed), voiced).max(1)
    context = nd.gaussian_filter1d(evidence, 12, mode="nearest")[:, None]
    trust = clip((context - 0.14) * 2.7)
    good = clip(0.67 * related + 0.33 * clear + 0.14 * sparse)
    like = 0.48 * raw + 0.52 * (2 * good - 1)
    like = np.maximum(like, 1.6 * harmonic + 0.40 * clear - 0.94)
    like = np.maximum(like, 1.7 * voiced - 0.96)
    like += 0.46 * trust - 0.54 * (1 - trust)
    like -= 0.65 * clip((sub - 0.52) * 1.5)
    # A short gap in a strongly supported phrase is not a new rest.
    mean = nd.gaussian_filter1d(trust, 30, axis=0, mode="nearest")
    peak = nd.maximum_filter1d(trust, 35, axis=0)
    body = clip((0.42 * trust + 0.32 * mean + 0.26 * peak - 0.13) * 3.5)
    return np.clip(like, -1, 1).astype("f"), body


def connect(gate, pitch, active):
    """Soft release across short uncertain spans. Never bridge long rests."""
    strong = active & (gate > 0.30)
    if not strong.any():
        return gate, pitch
    where = np.arange(len(gate))
    left = np.maximum.accumulate(np.where(strong, where, -999))
    right = np.minimum.accumulate(np.where(strong, where, len(gate) + 999)[::-1])[::-1]
    bridge = (right - left <= 18) & (~strong)
    near = np.clip(np.where(where - left <= right - where, left, right), 0, len(gate) - 1)
    pitch = np.where((~active) | bridge, pitch[near], pitch)
    gate = np.where(bridge, np.maximum(gate, 0.97 * gate[near]), gate)
    gate = np.maximum(gate, 0.83 * nd.maximum_filter1d(gate, 5))
    return nd.gaussian_filter1d(gate, 1.45), pitch
