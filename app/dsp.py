"""Mixture-preserving melody and vocal separation. Arrays are samples x stereo."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import fft, signal
from scipy import ndimage as ndi

from app.weights import verify

ROOT = Path(__file__).resolve().parents[1]
SR, FFT, HOP = 44100, 6144, 512
PITCH = "pitch"
MDX = "mdx"


@lru_cache(2)
def network(name):
    path = verify(name)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


WIN = signal.windows.hann(FFT, sym=False).astype("f")
FREQ = fft.rfftfreq(FFT, 1 / SR).astype("f")


def spectrum(wave, hop=HOP):
    # Use centered Hann frames, unscaled complex coefficients as in torch.stft.
    pad = FFT // 2
    data = np.pad(wave.T, ((0, 0), (pad, pad)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(data, FFT, axis=-1)[:, ::hop]
    return fft.rfft(frames * WIN, workers=2)


def inverse(spec, length, hop=HOP):
    frames = fft.irfft(spec, n=FFT, workers=2)
    frames *= WIN
    size = (frames.shape[1] - 1) * hop + FFT
    buf = np.zeros((2, size), "f")
    norm = np.zeros(size, "f")
    ww = WIN**2
    for i in range(0, FFT, hop):
        # Each offset within a frame contributes to disjoint hop-size slices.
        end = i + frames.shape[1] * hop
        buf[:, i:end] += frames[:, :, i : i + hop].reshape(2, -1)
        norm[i:end].reshape(-1, hop)[:] += ww[i : i + hop]
    r = slice(FFT // 2, FFT // 2 + length)
    return (buf[:, r] / norm[None, r]).T.copy()


MDX_N = 255 * 1024


def vocal_estimate(wave):
    """Estimate vocals by subtracting a compensated stereo MDX instrumental."""
    session = network(MDX)
    n = len(wave)
    block = np.pad(wave, ((0, MDX_N - n), (0, 0)))
    x = spectrum(block, 1024)
    feed = x[:, :, :-1].view("f").reshape(2, 256, 3072, 2)
    feed = np.ascontiguousarray(feed.transpose(0, 3, 2, 1).reshape(1, 4, 3072, 256))
    feed[:, :, :3] = 0
    pred = session.run(None, {"input": feed})[0].reshape(2, 2, 3072, 256)
    inst = np.zeros_like(x)
    inst[:, :, :-1] = (pred[:, 0] + 1j * pred[:, 1]).transpose(0, 2, 1)
    # Very low frequencies were removed from the model input. Preserve them.
    lead = x - inst * 1.022
    lead *= np.clip((FREQ - 32) / 40, 0, 1) * np.clip((20500 - FREQ) / 3800, 0, 1)
    return inverse(lead, MDX_N, 1024)[:n]


def choose_route(wave, check):
    """Probe several locations. The residual level is a heuristic, not a probability."""
    n = len(wave)
    count = min(4, max(1, round(n / (SR * 16))))
    starts = np.linspace(0, max(0, n - MDX_N), count * 2 + 1)[1::2].astype(int)
    scores = []
    cached = None
    for i, start in enumerate(starts):
        check(i, count)
        clip = np.asarray(wave[start : start + MDX_N])
        if np.max(np.abs(clip)) < 1e-5:
            continue
        voice = vocal_estimate(clip)
        if n <= MDX_N:
            cached = voice
        width = min(len(clip), 11025)

        def energy(a):
            return np.mean(a[: len(a) // width * width].reshape(-1, width, 2) ** 2, axis=(1, 2))

        total = energy(clip)
        part = energy(voice)
        active = total > max(1e-10, total.max() * 0.012)
        scores.extend((part[active] / (total[active] + 1e-10)).tolist())
    score = float(np.percentile(scores, 73)) if scores else 0.0
    return ("voice" if score > 0.072 else "melody"), score, cached


def pitch_posteriors(wave, frames, check):
    session = network(PITCH)
    mono = wave.mean(axis=1)
    if np.mean(mono**2) < 0.08 * np.mean(wave**2):
        mono = wave[:, np.argmax(np.mean(wave**2, axis=0))]
    audio = signal.resample_poly(mono, 1, 2)
    audio = np.pad(audio, (22 * 256, 43844))
    posterior = np.zeros((frames, 264), "f")
    # Center crop the 172-frame estimates, using a precise sample-aligned stride.
    for i in range(0, frames, 128):
        check()
        block = audio[i * 256 : i * 256 + 43844]
        note, contour = session.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:0"],
            {"serving_default_input_2:0": block[None, :, None]},
        )
        ns = ndi.maximum_filter1d(note[0].repeat(3, axis=1), 3, axis=1)
        valid = min(128, frames - i)
        posterior[i : i + valid] = (0.62 * contour[0] + 0.38 * ns)[22 : 22 + valid]
    return ndi.gaussian_filter(posterior, (0.95, 0.8))


def follow(score):
    """Viterbi with pitch jumps, local vibrato and a distinct rest state."""
    n, k = score.shape
    diff = np.abs(np.subtract.outer(np.arange(k + 1), np.arange(k + 1))).astype("f")
    trans = np.minimum(0.052 * diff**1.35, 0.92 + 0.014 * diff)
    trans[-1, :] = 0.72
    trans[:, -1] = 0.72
    trans[-1, -1] = 0
    trace = np.empty((n, k + 1), np.int16)
    value = np.zeros(k + 1, "f")
    for t in range(n):
        choices = value[None, :] - trans
        trace[t] = choices.argmax(axis=1)
        value = choices.max(axis=1)
        value[:k] += score[t]
    path = np.empty(n, int)
    best = value.argmax()
    for t in range(n - 1, -1, -1):
        path[t] = best
        best = trace[t, best]
    return path


def transition_mask(bands, f0, gate, focus, mag, dev=(np, ndi, FREQ)):
    """Keep both harmonic stacks while a note releases into the next attack."""
    xp, filters, freq_grid = dev
    # Look across the turn rather than treating a vibrato cycle as a new note.
    frames = len(gate)
    if frames < 5:
        return bands * gate[:, None], xp.zeros((frames, 1), "f")
    semitone = 12 * xp.log2(f0)
    smooth = filters.median_filter(semitone, 5, mode="nearest")
    left = xp.maximum(xp.arange(frames) - 4, 0)
    right = xp.minimum(xp.arange(frames) + 4, frames - 1)
    jump = xp.abs(smooth[right] - smooth[left])
    pair = xp.minimum(gate[left], gate[right])
    turn = xp.clip((jump - 0.46) / 0.5, 0, 1) * xp.clip((pair - 0.24) / 0.45, 0, 1)
    turn = filters.gaussian_filter1d(filters.maximum_filter1d(turn, 11), 2)
    # Rapid bow and finger movements broaden upper partials most.
    expanded = filters.maximum_filter1d(bands, 13, axis=1)
    bands += (expanded - bands) * turn[:, None] * xp.clip((freq_grid - 300) / 1050, 0, 1)
    core = bands * gate[:, None]
    if turn.max() < 0.01:
        return core, turn[:, None]
    # Preserve the incoming and outgoing combs separately, with no filled-in
    # frequencies between them. Use the *current* frame's stereo evidence.
    # If a bin is already ringing before a new note, or still rings well past
    # the old one, leave that sustained background out of the extension.
    level = filters.gaussian_filter(mag, (1.3, 0.8))
    extra = xp.zeros_like(core)
    for side in (-1, 1):
        ref = xp.clip(xp.arange(frames) - side * 12, 0, frames - 1)
        floor = level[ref] * (1 - core[ref])
        novelty = xp.clip(1.16 - 0.81 * floor / (level + 1e-6), 0, 1)
        extended = filters.maximum_filter1d(
            core, 10, axis=0, origin=-5 if side == 1 else 4, mode="nearest"
        )
        extra = xp.maximum(extra, (extended - core) * novelty)
    combined = xp.minimum(1, core + extra * turn[:, None] * (0.55 + 0.45 * focus))
    # Two-sided persistence keeps a sustained chord underneath a turn, even
    # when the source lacks stereo cues. Check beyond the note overlap itself.
    prev = xp.maximum(xp.arange(frames) - 13, 0)
    following = xp.minimum(xp.arange(frames) + 13, frames - 1)
    sustained = xp.minimum(level[prev], level[following]) / (level + 1e-6)
    protect = xp.clip((sustained - 0.22) * 1.4, 0, 1)
    combined *= 1 - 0.50 * protect * turn[:, None]
    return combined, turn[:, None]


def treble_protection(mag, distance, first, dev=(np, ndi, FREQ)):
    """Detect short broadband hits and noisy regions not aligned with the lead."""
    xp, filters, freq_grid = dev
    bins = mag[:, first:]
    upper = mag[:, (freq_grid >= 5000) & (freq_grid < 15500)]
    # A robust background level ignores the tall but isolated violin peaks.
    q = int(0.38 * upper.shape[1])
    floor = xp.partition(upper, q, axis=1)[:, q]
    before = upper[xp.maximum(0, xp.arange(len(upper)) - 6)]
    rise = xp.mean(upper > 1.95 * before + 1e-5, axis=1, dtype="f")
    swell = floor / (filters.gaussian_filter1d(floor, 13) + 1e-6)
    hit = xp.clip((rise - 0.43) * 4, 0, 1) * xp.clip((swell - 1.39) * 2.4, 0, 1)
    protect = filters.maximum_filter1d(hit, 11, origin=3, mode="nearest")
    protect = filters.gaussian_filter1d(protect, 1.3)
    # Let local harmonic peaks through the protector; do not gate a whole frame.
    level = filters.gaussian_filter(bins, (0.8, 1))
    noise = xp.clip(2.5 * floor[:, None] / (level + 1e-6), 0, 1)
    transient = protect[:, None] * noise**2 * xp.clip((freq_grid[None, first:] - 2800) / 1500, 0, 1)
    # Continuous stereo texture with no reliable foreground direction.
    background = filters.uniform_filter(distance[:, first:], (5, 59))
    ambience = xp.clip((background - 0.067) * 8, 0, 1) * xp.clip(
        (floor[:, None] / (level + 1e-6) - 0.25) * 1.65, 0, 1
    )
    return transient, ambience


def upper_partials(f0, gate, mag, dev=(np, ndi, FREQ)):
    """Look around each partial for vibrato and inharmonic motion, including weak tails."""
    xp, filters, freq_grid = dev
    first = int(np.searchsorted(FREQ, 1500))
    freq = freq_grid[None, first:]
    high = xp.clip((freq - 1500) / 1200, 0, 1)
    pitch = f0[:, None]
    spacing = xp.abs(freq - xp.rint(freq / pitch) * pitch)
    width = xp.minimum(16 + 0.017 * freq, 0.30 * pitch)
    vicinity = xp.exp(-0.5 * (spacing / width) ** 4)
    vicinity *= freq > 0.6 * pitch
    vicinity *= gate[:, None]
    vicinity = filters.maximum_filter1d(vicinity, 5, axis=0)
    voice = xp.clip(filters.maximum_filter1d(gate, 9) * 1.24, 0, 1)
    voice = filters.gaussian_filter1d(voice, 1.4)[:, None]
    # Exclude flat high-band attacks and stable frequencies between the notes.
    local = filters.gaussian_filter(mag[:, first:], (1.1, 1))
    spread = filters.uniform_filter1d(local, 37, axis=1)
    contrast = xp.clip((local / (spread + 1e-6) - 0.83) * 1.15, 0, 1)
    prev = xp.maximum(0, xp.arange(len(gate)) - 15)
    nxt = xp.minimum(len(gate) - 1, xp.arange(len(gate)) + 15)
    steady = xp.clip(xp.minimum(local[prev], local[nxt]) / (local + 1e-6), 0, 1)
    tone = xp.clip(vicinity * 1.2, 0, 1) * voice
    generic = tone * (0.24 + 0.76 * contrast) * (1 - 0.45 * steady)
    generic = filters.gaussian_filter(generic, (0.85, 1.2))
    return first, high, tone, voice, generic


def stationary_lines(x, first, tone, dev=(np, ndi, FREQ)):
    """Keep fixed, phase-coherent tones that aren't following the foreground."""
    xp, filters, freq_grid = dev
    keep = xp.zeros_like(tone)
    if len(tone) <= 36:
        return keep
    mid = (x[0, :, first:] + x[1, :, first:]) * 0.5
    cross = mid[5:] * mid[:-5].conj()
    norm = xp.abs(mid[5:]) ** 2 + xp.abs(mid[:-5]) ** 2

    def avg(v):
        return filters.uniform_filter1d(v, 35, axis=0, mode="constant")

    coherence = 2 * xp.abs(avg(cross)) / (avg(norm) + 1e-6)
    keep[2:-3] = xp.clip((coherence - 0.78) * 6, 0, 1)
    keep = filters.gaussian_filter(keep, (2, 0.5))
    return keep * (1 - filters.minimum_filter1d(tone, 31, axis=0, mode="nearest"))


class MelodyFilter:
    """Linear once estimated from the mix, so both stems stay complementary."""

    def __init__(
        self, mask, x, anchor, lock, turn, distance, coverage, details, focus, mag, dev=(np, ndi, FREQ)
    ):
        self.xp, filters, _ = dev
        xp = self.xp
        self.mask = mask
        first, high, tone, voice, generic = details
        upper = np.s_[:, first:]
        self.mask[upper] += high * xp.maximum(0, generic * (0.2 + 0.8 * focus[upper]) - self.mask[upper])
        keep = stationary_lines(x, first, tone, dev)
        self.mask[upper] *= 1 - 0.92 * keep * high
        percussion, ambient = treble_protection(mag, distance, first, dev)
        self.mask[upper] *= 1 - 0.68 * percussion
        self.blend = None
        if lock < 0.1:
            return
        # A mono mix cannot supply an independent backing reference. Also
        # bypass the projection when the solo image is wide or unstable.
        level = xp.abs(x[0]) + xp.abs(x[1])
        selected = level * (coverage > 0.68)
        centered = xp.sum(selected * (distance < 0.085)) / (selected.sum() + 1e-7)
        spread = xp.sum(level * (distance > 0.14)) / (level.sum() + 1e-7)
        trust = lock * xp.clip((centered - 0.4) * 2.8, 0, 1) * xp.clip((spread - 0.035) * 8, 0, 1)
        if trust < 0.05:
            return
        # Null the solo in a difference channel and predict the part of the
        # mid channel correlated with it. A local fit avoids assuming all
        # backing instruments share one pan. Regularization bounds the gain.
        mid = (x[1] + x[0]) * 0.5
        side = (x[1] - x[0]) * 0.5 - anchor * mid

        def pool(a):
            return filters.uniform_filter(a, (49, 3), mode="nearest")

        mid_power = xp.abs(mid) ** 2
        cross = mid.real * side.real + mid.imag * side.imag
        # Estimate the competing source mostly from cells clear of the solo.
        ratio = xp.abs(cross) / (mid_power + 1e-7)
        weight = 0.003 + 0.997 * xp.clip((ratio - 0.08) / 0.16, 0, 1)
        cov = pool(weight * cross)
        power = pool(weight * (xp.abs(side) ** 2 + 0.0006 * mid_power))
        self.slope = xp.clip(cov / xp.maximum(power, 1e-6), -4, 4)
        del level, selected, mid, side, mid_power, cross, ratio, weight, cov, power
        self.pan = anchor
        self.blend = trust * turn
        # Keep detuned attack components localized around the tracked harmonics.
        ridge = filters.maximum_filter(coverage, (7, 9))
        supported = xp.exp(-68 * distance**2)
        self.coverage = xp.minimum(1, coverage + supported * (ridge - coverage) * 0.92)
        del ridge, supported

        # A stereo difference signal supplies a second observation at high
        # frequencies. Require close agreement with the foreground image before
        # extending suppression to any energy outside of the harmonic bands.
        direct = xp.exp(-90 * distance[upper] ** 2)
        direct = filters.gaussian_filter(direct, (0.8, 1.1))
        aligned = xp.exp(-45 * xp.maximum(distance[upper] - 0.105, 0) ** 2)
        aligned = filters.gaussian_filter(aligned, (0.75, 0.7))
        tracked = xp.maximum(tone, voice * direct)
        self.coverage[upper] += high * xp.maximum(0, tracked - self.coverage[upper])
        self.coverage[upper] *= 1 - high * (1 - aligned) * 0.96
        self.coverage[upper] *= 1 - 0.95 * high * keep
        self.coverage[upper] *= 1 - xp.maximum(0.63 * percussion, 0.255 * ambient * high)
        self.blend = xp.broadcast_to(self.blend, mask.shape).copy()
        self.blend[upper] = xp.maximum(self.blend[upper], high * trust)

    def apply(self, x, strength):
        xp = self.xp

        def gain(bands):
            return xp.minimum(0.998, bands * (strength * 1.07))

        out = x * gain(self.mask)
        if self.blend is not None:
            mid = (x[0] + x[1]) * 0.5
            side = (x[1] - x[0]) * 0.5 - self.pan * mid
            solo = (mid - self.slope * side) * gain(self.coverage)
            for c, p in enumerate((1 - self.pan, 1 + self.pan)):
                out[c] += self.blend * (p * solo - out[c])
        return out


def observe(x, wave, violin, check):
    """Joint neural/spectral pitch candidates, spatially selective harmonic mask."""
    n = x.shape[1]
    prob = pitch_posteriors(wave, n, check)
    grid = np.arange(264)
    hz = (27.5 * 2 ** (grid / 36)).astype("f")
    pick = (hz >= (185 if violin else 88)) & (hz <= (2300 if violin else 1760))
    hz = hz[pick]
    prob = prob[:, pick]
    mag = np.sqrt((np.abs(x[0]) ** 2 + np.abs(x[1]) ** 2) * 0.5)
    # Attenuate non-tonal broadband attacks and diffuse stereo energy in the score.
    coherence = np.abs(x[0] + x[1]) / (2 * mag + 1e-7)
    peaks = np.maximum(mag - 0.72 * ndi.uniform_filter1d(mag, 17, axis=1), 0)
    pan = (np.abs(x[1]) - np.abs(x[0])) / (np.abs(x[1]) + np.abs(x[0]) + 1e-6)
    peaks *= 0.67 + 0.33 * coherence
    bank = ndi.maximum_filter1d(peaks, 3, axis=1)
    bins = hz * FFT / SR
    candidates = np.zeros((n, len(hz)), "f")
    for h in range(1, 10):
        b = np.rint(bins * h).astype(int)
        a = bank[:, b]
        candidates += np.sqrt(a) * (h**-0.74)
    # Reduce lower octave errors. Prefer a supported fundamental, without requiring it.
    fund = np.sqrt(bank[:, np.rint(bins).astype(int)])
    candidates += 0.42 * fund
    candidates *= np.clip((hz / 250) ** 0.23, 0.68, 1.12)
    absolute = candidates.max(axis=1, keepdims=True)
    relative = candidates / (absolute + 1e-6)
    norm = np.maximum(1e-4, np.quantile(absolute, 0.85)).astype("f")
    loud = np.clip(absolute / norm, 0, 1.2)
    tonal = np.clip(prob * 1.9, 0, 1)
    # A single foreground player tends to have a stable image across partials.
    # Learn the pan prior from strong frames, then discount continuous backing notes.
    bi = np.rint(bins[:, None] * np.arange(1, 5)).astype(int)
    w = mag[:, bi]
    pos = np.sum(pan[:, bi] * w, axis=2) / (w.sum(2) + 1e-5)
    pos = ndi.gaussian_filter1d(pos, 2, axis=0)
    hot = np.argmax(0.65 * relative + 0.35 * tonal, axis=1)
    hist, edges = np.histogram(pos[np.arange(n), hot], bins=41, range=(-1, 1), weights=loud[:, 0])
    axis = (edges[1:] + edges[:-1]) / 2
    anchor = axis[np.argmax(ndi.gaussian_filter1d(hist, 1.6) * np.exp(-4 * axis**2))]
    hot_pan = pos[np.arange(n), hot]
    localized = (loud[:, 0] > 0.63) & (np.abs(hot_pan - anchor) < 0.095)
    if localized.any():
        anchor = np.median(hot_pan[localized])
    spatial_prior = np.clip((localized.sum() / max(1, (loud[:, 0] > 0.63).sum()) - 0.37) * 2.6, 0, 1)
    stability = ndi.uniform_filter1d(tonal, size=230, axis=0)
    priority = np.exp(-9 * (pos - anchor) ** 2)
    evidence = (0.57 * relative + 0.43 * tonal) * np.clip(1.7 * loud, 0, 1)
    evidence += 0.24 * (priority - 1) - 0.16 * np.maximum(0, stability - 0.33)
    evidence += 0.055 * np.clip(np.log2(hz / 370), -1, 1) * loud
    # A backing note's upper partial can coincide with the next solo note.
    # Penalize its fundamental only if it comes from a different direction.
    fund_pan = ndi.median_filter(pan[:, bi[:, 0]], size=(7, 1))
    away = np.clip((np.abs(fund_pan - anchor) - 0.105) / 0.18, 0, 1)
    evidence -= 0.285 * spatial_prior * away * np.clip(w[:, :, 0] / (w.mean(2) + 1e-5), 0, 1)
    # Very flat spectra should not trigger a melody just because one bin wins.
    confidence = np.clip((relative.max(1) - np.mean(relative, axis=1) - 0.14) * 2.3, 0, 1)
    evidence *= 0.59 + 0.41 * confidence[:, None]
    score = ndi.gaussian_filter1d(evidence, 1.2, axis=0)
    return hz, score, mag, peaks, pan, pos, anchor, spatial_prior, loud, tonal, relative


def melody_filter(x, wave, violin, check):
    """Original short-context decoder retained as a comparison baseline."""
    n = x.shape[1]
    hz, score, mag, peaks, pan, pos, anchor, spatial_prior, loud, _, _ = observe(x, wave, violin, check)
    bins = hz * FFT / SR
    path = follow(score - 0.53)
    present = path < len(hz)
    idx = np.minimum(path, len(hz) - 1)
    row = np.arange(n)
    gate = np.clip((score[row, idx] - 0.44) * 3.75, 0, 1) * present
    gate = ndi.gaussian_filter1d(gate, 2.05)
    # Refine F0 off the pitch grid using several actual partials (including vibrato).
    base = bins[idx]
    weights = np.zeros(n, "f")
    shift = np.zeros(n, "f")
    for h in range(1, 9):
        expected = base * h
        b = np.round(expected).astype(int)[:, None] + np.arange(-5, 6)
        dist = b - expected[:, None]
        amps = peaks[row[:, None], b] * np.exp(-0.5 * (dist / (0.95 + 0.009 * expected[:, None])) ** 2)
        mass = amps.sum(axis=1) * min(h, 4)
        shift += np.sum(amps * dist, axis=1) * min(h, 4) / h
        weights += mass
    base += np.clip(shift / (weights + 1e-6), -0.015 * base, 0.015 * base)
    f0 = base * SR / FFT
    # Estimate the stereo direction from weighted partials without forcing center pan.
    partials = np.rint(base[:, None] * np.arange(1, 8)).astype(int)
    mass = mag[row[:, None], partials]
    direction = (pan[row[:, None], partials] * mass).sum(1) / (mass.sum(1) + 1e-6)
    direction = ndi.median_filter(direction, size=13) * 0.65 + 0.35 * anchor
    # When the foreground image is stable and distinct, protect other players
    # during solo rests. If the recording is mono this factor is neutral.
    lock = spatial_prior
    reliable = (gate > 0.7) & (loud[:, 0] > 0.7)
    if np.count_nonzero(reliable) > 42:
        offset = np.abs(pos[row, idx] - anchor)
        lock = np.clip((np.mean(offset[reliable] < 0.105) - 0.42) * 2.7, 0, 1)
        offaxis = np.abs(ndi.median_filter(pos[row, idx], size=9) - anchor)
        outside = np.clip((offaxis - 0.105) / 0.16, 0, 1)
        gate *= 1 - 0.96 * lock * ndi.gaussian_filter1d(outside, 3.0)
    focus = np.exp(-7.5 * (pan - direction[:, None]) ** 2)
    distance = np.abs((x[1] - x[0]) - anchor * (x[0] + x[1])) / (2 * mag + 1e-6)
    tight = np.exp(-20 * np.maximum(distance - 0.044, 0) ** 2)
    focus += 0.88 * lock * (tight - focus)
    check()
    # Smooth flat-top harmonic bands, narrower than the gap to adjacent partials.
    k = np.arange(mag.shape[1], dtype="f")[None, :]
    harmonic = np.rint(k / base[:, None])
    center = harmonic * base[:, None]
    bandwidth = np.minimum(1.68 + 0.0095 * center, 0.235 * base[:, None])
    mask = np.exp(-0.5 * ((k - center) / bandwidth) ** 4)
    # Roll off the conservative base mask. The separate upper-partial
    # estimate below spans the full spectrum and needs stronger evidence.
    mask *= (harmonic >= 1) & (harmonic <= 36)
    mask *= np.clip((17000 - FREQ) / 7000, 0, 1)
    del peaks, center, bandwidth, harmonic, pan, tight
    mask, turn = transition_mask(mask, f0, gate, focus, mag)
    check()
    coverage = ndi.gaussian_filter(mask, (0.8, 0.4))
    mask *= 0.14 + 0.86 * focus
    mask = ndi.gaussian_filter(mask, (0.88, 0.38))
    # F0 is positive here. A silent frame has gate near zero. Form the
    # frequency ratios before replacing pitches in unvoiced frames with 0.
    details = upper_partials(f0, gate, mag)
    check()
    f0[~present] = 0
    return MelodyFilter(mask, x, anchor, lock, turn, distance, coverage, details, focus, mag), f0, gate


def denoise(estimate, amount, clarity=0.0):
    """Mild time-frequency noise attenuation. Shared gain preserves stereo balance."""
    if amount <= 0:
        return estimate
    spec = spectrum(estimate)
    power = np.mean(np.abs(spec) ** 2, axis=0)
    floor = np.quantile(power[::3], 0.15, axis=0).astype("f")
    # Prevent steady narrowband notes from being misidentified as noise.
    floor = np.minimum(floor, ndi.median_filter(floor, 27) * 1.8)
    local = ndi.gaussian_filter(power, (2.0, 1.2))
    weight = np.clip(2.8 * floor / (local + 1e-10), 0, 1)
    # Protect pitched backing from the denoiser and avoid gain modulation
    # between notes. Broadband stationary noise still receives the full cut.
    broad = ndi.uniform_filter1d(local, 25, axis=1)
    tonal = np.clip((local / (broad + 1.0e-12) - 1.4) * 0.37, 0, 1)
    hold = ndi.gaussian_filter(ndi.maximum_filter1d(tonal, 7, axis=0), (3.0, 1.0))
    if clarity:
        # Preserve upper partials and transients above the stationary floor.
        # A flat, persistent noise bed must still be attenuated.
        start = np.searchsorted(FREQ, 2100)
        rise = np.clip((FREQ[start:] - 2100.0) / 3300.0, 0, 1)
        active = np.clip((local[:, start:] / (floor[start:] + 1.0e-9) - 1.25) * 0.85, 0, 1)
        presence = ndi.gaussian_filter(active, (2.0, 1.5)) * rise
        weight[:, start:] *= 1.0 - 0.75 * clarity * presence
    gain = 1 - amount * 0.64 * ndi.gaussian_filter(weight, (6.0, 2.0)) * (1 - 0.85 * hold)
    spec *= gain
    return inverse(spec, len(estimate))


def separate(wave, route, strength, check, cached=None):
    if route == "voice":
        lead = vocal_estimate(wave) if cached is None else cached
        return lead * strength, None
    x = spectrum(wave)
    filt, pitch, gate = melody_filter(x, wave, route == "violin", check)
    x = filt.apply(x, strength)
    return inverse(x, len(wave)), (pitch, gate)
