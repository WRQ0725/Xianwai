"""Phrase and player conditioned pitch tracking. No external network or score."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd
from scipy.spatial.distance import cdist

from app import device, dsp
from app import timbre as colour

SR, HOP, FFT = dsp.SR, dsp.HOP, dsp.FFT
STEP = 2 * HOP
K = 6


def clip(x):
    return np.clip(x, 0, 1)


def smooth(x, width):
    return nd.gaussian_filter1d(x, width, axis=0, mode="nearest")


@dataclass
class Observations:
    pitch: np.ndarray
    salience: np.ndarray
    pos: np.ndarray
    quality: np.ndarray
    signature: np.ndarray
    activity: np.ndarray
    share: np.ndarray
    colour: np.ndarray


def observe(wave, violin, check):
    """Keep competing peaks. Measure timbre at multiples of each F0, not fixed Hz."""
    x = dsp.spectrum(wave)
    hz, score, mag, peaks, pan, pos, _, _, loud, prob, rel = dsp.observe(x, wave, violin, check)
    score, prob, rel, mag, peaks = (v[::2] for v in (score, prob, rel, mag, peaks))
    row = np.arange(len(score))[:, None]
    rank = 0.48 * score + 0.28 * prob + 0.24 * rel
    rank[rank < nd.maximum_filter1d(rank, 6, axis=1)] = -1
    idx = np.argpartition(-rank, K, axis=1)[:, :K]
    idx = idx[row, np.argsort(-rank[row, idx])]
    power = (mag**2).sum(1) + 1e-8
    bins = hz[idx] * FFT / SR
    # The frequency of a partial is more precise than the pitch grid at high F0.
    energy = np.zeros_like(bins)
    delta = np.zeros_like(bins)
    for h in range(1, 7):
        expect = bins * h
        b = np.rint(expect[:, :, None]).astype(int) + np.arange(-5, 6)
        dist = b - expect[:, :, None]
        amps = peaks[row[:, :, None], b] * np.exp(
            -0.5 * (dist / (0.88 + 0.009 * expect[:, :, None])) ** 2
        )
        delta += (amps * dist).sum(2)
        energy += amps.sum(2) * h
    bins += np.clip(delta / (energy + 1e-6), -0.015 * bins, 0.015 * bins)
    harmonics = np.arange(1, 11)
    b = np.rint(bins[:, :, None] * harmonics).astype(int)
    w = np.clip(b, 0, mag.shape[1] - 1)

    def sample(a):
        return a[row[:, :, None], w] * (b < mag.shape[1])

    a = sample(nd.maximum_filter1d(mag, 5, axis=1))
    level = np.sqrt((a * a).sum(2) + 1e-8)
    pan_h = sample(nd.uniform_filter1d(mag * pan[::2], 3, axis=1)) / (
        sample(nd.uniform_filter1d(mag, 3, axis=1)) + 1e-6
    )
    direction_weights = a.copy()
    direction_weights[:, :, 0] *= 2.6
    loc = np.sum(pan_h * direction_weights, axis=2) / (direction_weights.sum(2) + 1e-6)
    dev = np.sum(np.abs(pan_h - loc[:, :, None]) * a, axis=2) / (a.sum(2) + 1e-6)
    # Include harmonic envelope, odd/even balance and local peak sharpness.
    envelope = np.sqrt(a / (level[:, :, None] + 1e-6))
    envelope /= np.linalg.norm(envelope, axis=2, keepdims=True) + 1e-6
    odd = np.linalg.norm(a[:, :, ::2], axis=2) / (level + 1e-6)
    concentration = np.max(a, axis=2) / (level + 1e-6)
    focus = sample(nd.uniform_filter1d(mag**2, 5, axis=1))
    all_bins = sample(nd.uniform_filter1d(mag**2, 17, axis=1))
    sharp = clip((focus.sum(2) * 5) / (all_bins.sum(2) * 17 + 1e-6))
    sig = np.concatenate(
        [envelope, 0.4 * odd[:, :, None], 0.55 * concentration[:, :, None], 0.38 * sharp[:, :, None]],
        axis=2,
    ).astype("f")
    share = clip(np.sqrt(1.7) * level / np.sqrt(power[:, None]))
    activity = clip(loud[::2] * 1.55)
    # Dissociate a loud octave of another line from a plausible fundamental.
    support = clip(2.7 * a[:, :, 0] / (level + 1e-6))
    score = (
        0.43 * score[row, idx] + (0.25 * rel[row, idx] + 0.20 * prob[row, idx] + 0.12 * share) * activity
    )
    score += (0.105 * (support - 1) + 0.13 * (odd - 0.78)) * activity
    score[rank[row, idx] < 0] = -1
    return Observations(
        bins * SR / FFT,
        score.astype("f"),
        loc.astype("f"),
        dev.astype("f"),
        sig,
        activity,
        share.astype("f"),
        colour.evidence(mag, bins),
    )


def gather(parts):
    return Observations(
        *(np.concatenate([getattr(p, k)[s] for p, s in parts]) for k in Observations.__annotations__)
    )


def scan(mix, violin, check, update):
    """Discard edge estimates. All chunks share the exact sample clock."""
    n = (len(mix) + STEP - 1) // STEP
    chunks = []
    for j in range(0, n, 600):
        check()
        update(15 + 26 * j / n, "分析候选声部 · %d / %d" % (j // 600 + 1, (n + 599) // 600))
        start = max(0, j - 46)
        a = observe(np.asarray(mix[start * STEP : (j + 646) * STEP]), violin, check)
        chunks.append((a, slice(j - start, min(j + 600, n) - start)))
    return gather(chunks)


def trace(obs, score, check):
    """Link adjacent candidates by pitch, timbre and pan, allowing real rests."""
    n = len(score)
    cost = np.zeros(K + 1, "f")
    links = np.zeros((n, K + 1), np.int8)
    pitch = 12 * np.log2(obs.pitch)
    for start in range(0, n, 360):
        check()
        cur = np.arange(start, min(start + 360, n))
        prev = np.maximum(0, cur - 1)
        jump = np.abs(pitch[cur, :, None] - pitch[prev, None, :])
        pan = np.abs(obs.pos[cur, :, None] - obs.pos[prev, None, :])
        tone = np.linalg.norm(obs.signature[cur, :, None] - obs.signature[prev, None, :], axis=-1)
        move = np.minimum(0.16 * jump**1.35, 0.45 + 0.017 * jump)
        move += 0.38 * clip(tone - 0.16) + 0.33 * clip(pan - 0.12)
        tr = np.full((len(cur), K + 1, K + 1), 0.50, "f")
        tr[:, :K, :K] = move
        tr[:, -1, -1] = 0
        for t, m in zip(cur, tr):
            choices = cost[None, :] - m
            links[t] = choices.argmax(1)
            cost = choices.max(1)
            cost[:K] += score[t]
    path = np.empty(n, int)
    best = cost.argmax()
    for t in range(n - 1, -1, -1):
        path[t], best = best, links[t, best]
    return path


@dataclass
class Portrait:
    features: np.ndarray
    notes: np.ndarray
    center: float
    width: float
    spatial: bool
    source: str


def portrait(obs, path, source, allow_unpitched=False):
    t = np.flatnonzero(path < K)
    idx = path[t]
    ok = (obs.salience[t, idx] > 0.55) & (obs.share[t, idx] > 0.34)
    t, idx = t[ok], idx[ok]
    if len(t) < 10:
        if source == "auto" or allow_unpitched:
            return None
        raise ValueError("参考里缺少清晰的持续音。请换用有几个独奏音符、伴奏较弱的片段。")
    # One prototype per short note fragment. Avoid fitting any single loud frame.
    step = max(4, len(t) // 64)
    last = len(t) // step * step

    def pool(a):
        x = a[t[:last], idx[:last]]
        return np.median(x.reshape((-1, step) + x.shape[1:]), axis=1)

    loc = obs.pos[t, idx]
    center = np.median(loc)
    width = np.quantile(abs(loc - center), 0.75)
    stable = width < 0.088 and np.median(obs.quality[t, idx]) < 0.087
    return Portrait(
        pool(obs.signature),
        pool(12 * np.log2(obs.pitch)),
        float(center),
        float(width),
        bool(stable and source != "file"),
        source,
    )


def affinity(obs, ref, check):
    if ref is None:
        return np.zeros_like(obs.salience), np.zeros_like(obs.salience)
    sim = np.empty_like(obs.salience)
    for j in range(0, len(sim), 512):
        check()
        sig = obs.signature[j : j + 512]
        diff = cdist(sig.reshape(-1, sig.shape[2]), ref.features)
        dist = diff.min(1).reshape(sig.shape[:2])
        sim[j : j + 512] = np.clip((0.38 - dist) * 3.8, -1, 1)
    # External audio may have a completely different mic/pan. Never import it.
    spatial = np.zeros_like(sim)
    if not ref.spatial and ref.source != "mix":
        # Infer the location *in this recording*, using only reliable candidates.
        # Absolute pan from an uploaded file has no meaning here.
        weight = clip((obs.salience - 0.55) * 5) * clip((0.105 - obs.quality) * 12)
        if ref.source == "file":
            weight *= clip((sim - 0.16) * 2)
        hist, edges = np.histogram(obs.pos, bins=81, range=(-1, 1), weights=weight)
        mid = np.argmax(nd.gaussian_filter1d(hist, 1.1))
        pos = (edges[mid] + edges[mid + 1]) / 2
        group = (abs(obs.pos - pos) < 0.056) & (weight > 0.19)
        if group.sum() > max(18, 0.065 * len(weight)) and weight[group].sum() > 0.48 * weight.sum():
            ref.width = float(np.std(obs.pos[group]))
            ref.center = float(np.median(obs.pos[group]))
            ref.spatial = True
    if ref.spatial:
        off = np.abs(obs.pos - ref.center)
        spread = np.quantile(off[obs.salience > 0.35], 0.9) if np.any(obs.salience > 0.35) else 0
        spatial = clip((spread - 0.075) / 0.14) * np.clip((0.088 - off) * 8.5, -1, 0.51)
    return sim, spatial


def at(a, path):
    return a[np.arange(len(path)), np.minimum(path, K - 1)]


def rival(obs, path, check):
    """Disallow a second label for the same note, incl. strong integer overtones."""
    ratio = obs.pitch / at(obs.pitch, path)[:, None]
    harmonic = np.maximum(ratio, 1 / ratio)
    alias = (harmonic < 1.065) | ((abs(harmonic - np.round(harmonic)) < 0.047) & (harmonic < 5))
    return trace(obs, obs.salience - 0.49 - 0.85 * alias * (path < K)[:, None], check)


def phrasing(obs, line):
    """Measure melodic development and ostinato inside each moving phrase."""
    ok = line < K
    p = np.round(12 * np.log2(at(obs.pitch, line))).astype("f")
    p = nd.median_filter(p, 5, mode="nearest")
    # Count separate note events, not individual frames of a trill.
    change = ok & np.r_[True, (~ok[:-1]) | (np.diff(p) != 0)]
    changes = nd.maximum_filter1d(change, 4)
    density = smooth(changes.astype("f"), 37)
    voiced = smooth(ok.astype("f"), 37)
    mean = smooth(p * ok, 37) / (voiced + 1e-6)
    variety = np.sqrt(smooth((p - mean) ** 2 * ok, 37) / (voiced + 1e-6))
    # Compare both note and onset patterns at lags from ~0.5 to 3.0 seconds.
    repeats = np.zeros(len(p), "f")
    for lag in range(21, min(132, len(p) // 2), 3):
        match = ok[lag:] & ok[:-lag] & (p[lag:] == p[:-lag])
        match &= changes[lag:] == changes[:-lag]
        freq = nd.uniform_filter1d(match.astype("f"), 79, mode="constant")
        repeats[lag:] = np.maximum(repeats[lag:], freq)
        repeats[:-lag] = np.maximum(repeats[:-lag], freq)
    return clip(density * 3.6) * clip(variety * 0.66) - 0.72 * clip((repeats - 0.54) * 2.6)


def route_bias(obs, path, amount):
    diff = 12 * np.log2(obs.pitch / at(obs.pitch, path)[:, None])
    return np.exp(-0.8 * diff**2) * (path < K)[:, None] * amount[:, None]


@dataclass
class Plan:
    f0: np.ndarray
    gate: np.ndarray
    other: np.ndarray
    pan: np.ndarray
    strength: np.ndarray
    ref: Portrait | None
    phrases: list
    confidence: np.ndarray | None = None

    def region(self, start, count):
        frames = (start + np.arange(count) * HOP) / STEP
        idx = np.minimum(np.rint(frames).astype(int), len(self.f0) - 1)

        def interp(a):
            return np.interp(frames, np.arange(len(a)), a).astype("f")

        return self.f0[idx], interp(self.gate), self.other[idx], interp(self.pan), interp(self.strength)


@dataclass
class Guide:
    pitch: np.ndarray
    source: str = "guide"


def melody_guide(wave, violin, check, update):
    """Convert a synchronized, monophonic performance into note evidence only."""
    guide = scan(wave, violin, check, lambda p, msg: update(6 + (p - 15) * 0.3, "分析同步旋律"))
    line = trace(guide, guide.salience - 0.47, check)
    pitches = at(guide.pitch, line) * (line < K)
    if np.count_nonzero(pitches) < 9:
        raise ValueError("未在同步参考中检测到旋律，请检查音高、起点和静音段。")
    return Guide(pitches)


def note_support(frequencies, guide):
    # Tolerate slight timing differences but never align an unrelated melody
    # simply because it has a similar contour.
    amount = np.zeros_like(frequencies)
    ticks = np.arange(len(frequencies))
    for lag in range(-4, 5):
        target = guide.pitch[np.clip(ticks + lag, 0, len(guide.pitch) - 1)]
        diff = 12 * np.log2(frequencies / np.maximum(target, 1)[:, None])
        amount = np.maximum(amount, np.exp(-0.5 * (diff / 0.63) ** 2) * (1 - 0.052 * abs(lag)))
    return amount


def decide(obs, check, ref=None, protected=()):
    first = trace(obs, obs.salience - 0.49, check)
    second = rival(obs, first, check)
    role = phrasing(obs, first) - phrasing(obs, second)
    guide = ref if isinstance(ref, Guide) else None
    identity = ref is not None and guide is None
    if guide is not None:
        ref = None
    elif not identity:
        ref = portrait(obs, first, "auto")
    timbre, location = affinity(obs, ref, check)
    # A repeated figure under a moving line is evidence for accompaniment.
    # Only the foreground-following mode may freely pass a theme to a new player.
    context = route_bias(obs, first, role) - route_bias(obs, second, role)
    score = obs.salience - 0.49
    if guide is not None:
        timbre = note_support(obs.pitch, guide)
        score = score * 0.72 + 1.24 * timbre - 0.58
    elif identity:
        score = score - 0.135 + 0.34 * timbre + 0.95 * location + 0.022 * context
    else:
        score = score + 0.044 * timbre + 0.45 * location + 0.072 * context
    adapt = colour.tonal(ref)
    if adapt:
        timbre, trust = colour.adapt(obs, timbre)
        score = obs.salience - 0.69 + 0.24 * timbre + 0.05 * context + 0.41 * (trust - 0.58)
        score += 0.20 * (obs.share - 0.52) + 0.32 * location
    times = np.arange(len(score)) * STEP / SR
    for start, end in protected:
        score[(times >= start) & (times < end)] = -2
    path = trace(obs, score, check)
    other = rival(obs, path, check)
    present = path < K
    # Short interruptions within a connected line are different from long rests.
    merit = at(score, path)
    seen = smooth(present.astype("f"), 12)
    activity = smooth(merit * present, 10) / (seen + 0.01)
    gate = clip(0.59 + 1.95 * merit + 0.8 * activity) * present * clip(obs.activity[:, 0] * 1.55)
    if identity:
        gate *= clip(0.60 + 2.6 * activity + seen * 0.29)
    gate = smooth(gate.astype("f"), 0.86)
    f0 = at(obs.pitch, path)
    if adapt:
        gate, f0 = colour.connect(gate, f0, present)
        gate = np.minimum(1.0, gate * 1.13) * smooth(trust[:, 0], 2.2)
    other_hz = at(obs.pitch, other) * (other < K)
    pos = at(obs.pos, path)
    # Stable sources can be separated spatially. A reverberant room cannot
    # be reduced to a single left/right gain, even during one sustained note.
    coverage = smooth(gate, 23)
    mean = smooth(pos * gate, 23) / (coverage + 1e-6)
    width = smooth((np.abs(pos - mean) + at(obs.quality, path)) * gate, 23) / (coverage + 1e-6)
    lock = clip((0.18 - width) * 9.5) * clip(coverage * 3)
    if ref and ref.spatial:
        mean = 0.93 * ref.center + 0.07 * mean
        lock = np.maximum(lock, clip((0.20 - width) * 10))
    phrases = []
    spans = nd.binary_closing(gate > 0.42, structure=np.ones(17, bool), border_value=0)
    spans[:8] |= gate[:8] > 0.42
    spans[-8:] |= gate[-8:] > 0.42
    for (s,) in nd.find_objects(nd.label(spans)[0]):
        if s.stop - s.start < 7:
            continue
        voiced = gate[s] > 0.42
        p = f0[s][voiced]
        if not len(p):
            continue
        phrases.append(
            dict(
                start=round(float(times[s.start]), 2),
                end=round(float(times[s.stop - 1] + STEP / SR), 2),
                hz=round(float(np.median(p)), 1),
                match=round(float(at(timbre[s], path[s])[voiced].mean()), 3),
                overlap=round(float(np.mean(other_hz[s] > 0)), 3),
            )
        )
    confidence = None
    if adapt:
        # A melody can continue while its identity becomes ambiguous. Store
        # this separately so the renderer can retain the competing chord.
        evidence = at(timbre, path)
        reliability = clip(0.52 + 0.70 * evidence) * present
        confidence = smooth(nd.maximum_filter1d(reliability, 9), 5)
    return Plan(f0, gate, other_hz, mean, lock, ref, phrases, confidence)


def reference(clip_audio, source, violin, check, allow_unpitched=False):
    if len(clip_audio) < SR or not np.isfinite(clip_audio).all() or abs(clip_audio).max() < 1e-5:
        raise ValueError("请提供至少 1 秒、非静音的目标独奏参考。")
    obs = scan(clip_audio, violin, check, lambda *a: None)
    return portrait(obs, trace(obs, obs.salience - 0.49, check), source, allow_unpitched)


def trail(mask, mag, diffuse, competitor, f0, gate, dev):
    """Carry strong peaks forward only while their measured energy is falling."""
    xp, nd, grid = dev

    def clip(a):
        return xp.clip(a, 0, 1)

    if diffuse.max() < 0.1:
        return mask
    limit = np.searchsorted(dsp.FREQ, 14200)
    floor = nd.uniform_filter1d(mag[:, :limit], 29, axis=1)
    level = nd.gaussian_filter(mag[:, :limit], (1.4, 1.0))
    # Track several simultaneous decays. Suppress later independent attacks.
    # Fast alternating notes can be mistaken for a duet. Allow a brief nearby
    # note to enter only if it takes over the local peak, and does not sustain
    # underneath the line. A true held second part is protected.
    upper = np.searchsorted(dsp.FREQ, 3100)
    lo = level[:, :upper]
    steps = xp.abs(12 * xp.log2(xp.maximum(1, grid[None, :upper]) / f0[:, None]))
    peak = nd.maximum_filter1d(lo, 7, axis=1)
    strong = clip((peak / (lo.max(1, keepdims=True) + 1e-6) - 0.29) * 3.2)
    near = clip((5.7 - steps) * 0.65)
    short = nd.uniform_filter1d(strong, 81, axis=0, mode="constant")
    attack = strong * near * clip((0.54 - short) * 6) * gate[:, None]
    attack = nd.maximum_filter(attack, (12, 5))
    attack = nd.gaussian_filter(attack, (1.2, 1.5))
    mask[:, :upper] = xp.maximum(mask[:, :upper], attack * diffuse)
    # A second estimate at the immediately preceding pitch is often the
    # reverberation of the solo itself. Require prior ownership of these bins.
    history = nd.maximum_filter1d(mask[:, :limit], 32, axis=0, origin=15, mode="nearest")
    history = history[xp.maximum(0, xp.arange(len(history)) - 7)]
    competitor[:, :limit] *= 1 - 0.98 * history
    peaks = level * mask[:, :limit] * clip((level / (floor + 0.00001) - 0.90) * 1.9)
    tail = device.decay(peaks, xp)
    extra = clip(1.95 * tail / (level + 1e-6) - 0.32)
    extra *= (1 - 0.85 * competitor[:, :limit]) * diffuse
    mask[:, :limit] = xp.maximum(mask[:, :limit], nd.gaussian_filter(extra, (1.1, 0.75)))
    mask[:, :upper] = xp.maximum(mask[:, :upper], attack * diffuse)
    return mask


def render(wave, plan, start, strength, check, dev=device.CPU, refine=False):
    xp, filters, grid = dev
    x = device.transform(wave, FFT, HOP, dev)
    n = x.shape[1]
    f0, gate, other, pan, locks = plan.region(start, n)
    if gate.max() < 0.01 or not strength:
        return np.zeros_like(wave), (f0 * 0, gate * 0)
    use = gate > 0.3
    lock = np.median(locks[use]) if use.any() else 0.0
    anchor = np.median(pan[use]) if use.any() else 0.0
    if plan.ref and plan.ref.spatial:
        anchor = plan.ref.center
    # Don't use a common projection on a section where the front player changes.
    if use.any() and np.percentile(np.abs(pan[use] - anchor), 80) > 0.09:
        lock = 0.0

    def clip(a):
        return xp.clip(a, 0, 1)

    f0, gate, other, pan, locks = [xp.asarray(v) for v in (f0, gate, other, pan, locks)]
    mag = xp.sqrt((xp.abs(x[0]) ** 2 + xp.abs(x[1]) ** 2) * 0.5)
    distance = xp.abs((x[1] - x[0]) - pan[:, None] * (x[0] + x[1])) / (2 * mag + 1e-6)
    focus = xp.exp(-20 * xp.maximum(distance - 0.049, 0) ** 2)
    # In halls the spatial prior is deliberately relaxed for direct and late sources.
    diffuse = (1 - clip(locks * 1.18))[:, None]
    if plan.ref and plan.ref.spatial:
        diffuse *= 0.06
        lock = max(lock, 0.88)
    focus += (1 - focus) * diffuse
    check()
    b = f0[:, None] * FFT / SR
    k = xp.arange(mag.shape[1], dtype="f")[None, :]
    h = xp.rint(k / b)
    width = xp.minimum(1.78 + 0.010 * h * b, 0.235 * b)
    bands = xp.exp(-0.5 * ((k - h * b) / width) ** 4) * (h >= 1)
    bands *= (h <= 36) * clip((17000 - grid) / 7000)
    del h, width
    mask, turn = dsp.transition_mask(bands, f0, gate, focus, mag, dev)
    check()
    # Give a distinct competing line priority at its own fundamental and suppress
    # mask growth across its sustained partials. Co-located unison is ambiguous.
    rival = xp.maximum(1, other[:, None] * FFT / SR)
    h = xp.rint(k / rival)
    matches = xp.exp(-0.5 * ((k - h * rival) / (1.48 + 0.004 * k)) ** 4)
    matches *= (h >= 1) & (h <= 9) & (other[:, None] > 0)
    matches *= xp.where(h == 1, 1.0, 0.58).astype("f")
    matches = filters.gaussian_filter1d(matches, 1.6, axis=0)
    del h, bands
    if refine and colour.tonal(plan.ref):
        # The short-window stage tracks a second pitch and the decay of
        # the old one. Avoid assigning broad intervening bands twice.
        mask = filters.gaussian_filter(mask, (1.25, 0.48))
    else:
        mask = trail(mask, mag, diffuse, matches, f0, gate, dev)
    # A momentary peak trading places with the main line can be an ornament.
    # Reserve the stronger veto for a sustained second voice.
    persistence = filters.uniform_filter1d(matches, 43, axis=0)
    mask *= 1 - 0.55 * matches * diffuse * clip((persistence - 0.18) * 3)
    coverage = filters.gaussian_filter(mask, (0.8, 0.4))
    mask *= 0.14 + 0.86 * focus
    mask = filters.gaussian_filter(mask, (0.88, 0.38))
    details = dsp.upper_partials(f0, gate, mag, dev)
    check()
    filt = dsp.MelodyFilter(mask, x, anchor, lock, turn, distance, coverage, details, focus, mag, dev)
    first, high, tone, voice, generic = details
    # Do not confuse the fixed partial of a held solo with backing just because
    # its phase is coherent. Require harmonic support and an active trajectory.
    filt.mask[:, first:] = xp.maximum(
        filt.mask[:, first:], coverage[:, first:] * diffuse * (1 - 0.62 * matches[:, first:])
    )
    check()
    lead = device.inverse(filt.apply(x, 1.0 if refine else strength), len(wave), FFT, HOP, dev)
    del (
        x,
        filt,
        focus,
        distance,
        coverage,
        mask,
        mag,
        details,
        high,
        tone,
        voice,
        generic,
        persistence,
        matches,
    )
    if refine:
        from app.refine import continuous, recover

        lead = recover(wave, lead, plan, start, check, dev)
        if colour.tonal(plan.ref):
            check()
            lead = continuous(wave, lead, plan, start, dev)
        lead *= strength
    f0[gate < 0.28] = 0
    return device.host(lead), (device.host(f0), device.host(gate))
