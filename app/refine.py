"""Reassign short notes, attack partials and coherent leakage on a faster grid."""

import numpy as np

from app import device, dsp, timbre

N = 1536
HOP = 128
BIN = dsp.SR / N


def spatial_residual(x, z, mag, anchor, mask, gate, fixed, xp, nd):
    """Use the null of the target direction as a local backing observation."""
    mid = (x[1] + x[0]) * 0.5
    side = (x[1] - x[0]) * 0.5 - anchor * mid
    level = xp.abs(mid)
    width = xp.abs(side)
    distance = width / (level + 1.0e-6)
    direct = xp.exp(-7000 * distance**2)
    # When two fixed gain vectors describe almost the entire residual,
    # the inverse of their 2x2 mixing matrix also resolves unison.
    power = level**2
    alt = (side.real * mid.real + side.imag * mid.imag) / (power + 1.0e-8)
    reliable = (distance > 0.16) & (distance < 1.5) & (xp.abs(alt) > 0.97 * distance)
    frac = float((power * reliable).sum() / (power.sum() + 1.0e-7))
    if fixed and frac > 0.24:
        offset = float((alt * power * reliable).sum() / ((power * reliable).sum() + 1.0e-8))
        purity = float((power * (xp.abs(alt - offset) < 0.025) * reliable).sum()) / (
            1.0e-6 + float((power * reliable).sum())
        )
        if abs(offset) > 0.20 and purity > 0.83:
            cluster = reliable & (xp.abs(alt - offset) < 0.025)
            offset = float((power * alt * cluster).sum() / (1.0e-8 + (power * cluster).sum()))
            projected = mid - side / offset
            # The line may briefly disappear from the pitch tracker in unison.
            # Only bridge it when two tight pan clusters explain the mixture.
            mono = projected * xp.maximum(gate, nd.maximum_filter1d(gate, 151) * 0.96)[:, None]
            return xp.stack([mono * (1 - anchor), mono * (1 + anchor)]) - (x - z)
    # A broadband component present only in the target direction can be
    # detached even if it has no harmonic frequency (bow and key noise).
    support = xp.clip((level / (mag + 1.0e-6) - 0.02) * 5, 0, 1)
    direct = nd.gaussian_filter(direct * support, (1.0, 0.45)) * xp.exp(-670 * distance**2)

    def pool(a):
        return nd.uniform_filter(a, (35, 5), mode="nearest")

    weight = 0.008 + 0.992 * xp.clip((width / (level + 1.0e-6) - 0.065) * 5, 0, 1)
    cross = mid.real * side.real + mid.imag * side.imag
    slope = xp.clip(
        pool(weight * cross) / xp.maximum(1.0e-7, pool(weight * (width**2 + 0.0007 * level**2))), -4, 4
    )
    solo = mid - slope * side
    quality = xp.clip(1.15 - 7.0 * distance, 0, 1)
    upper = xp.clip((xp.arange(level.shape[1], dtype="f") * BIN - 1800.0) / 1600.0, 0, 1)
    amount = xp.maximum(
        mask * quality * (0.03 + 0.42 * upper), direct * gate[:, None] * (0.75 + 0.20 * upper)
    )
    # Keep stationary high lines and broadband percussion in the backing.
    bright = mag[:, int(4000 / BIN) : int(15000 / BIN)]
    flat = xp.mean(bright, axis=1) / (xp.sqrt(xp.mean(bright**2, axis=1)) + 1.0e-8)
    wide = xp.clip((flat - 0.31) * 3.8, 0, 1)
    steady = xp.clip(nd.uniform_filter1d(mag, 99, axis=0) / (mag + 1.0e-6) - 0.33, 0, 1)
    amount *= 1 - 0.95 * upper * xp.maximum(wide[:, None], steady)
    return (xp.stack([solo * (1 - anchor), solo * (1 + anchor)]) - (x - z)) * amount


def nd_context(gate, idx, width=55):
    from scipy import ndimage

    return ndimage.maximum_filter1d(gate, width)[idx]


def recover(wave, lead, plan, start, check, dev):
    """One bounded residual update. The original mix supplies phase at attacks."""
    xp, nd, _ = dev

    def clip(x):
        return xp.clip(x, 0, 1)

    def rms(x):
        return xp.sqrt((xp.abs(x[0]) ** 2 + xp.abs(x[1]) ** 2) * 0.5)

    x = device.transform(wave, N, HOP, dev)
    z = x - device.transform(lead, N, HOP, dev)
    m = rms(x)
    n, k = m.shape
    from app.roles import STEP

    idx = np.minimum(np.rint((start + np.arange(n) * HOP) / STEP).astype(int), len(plan.f0) - 1)
    base, gate, rival = [xp.asarray(a[idx], dtype="f") for a in (plan.f0, plan.gate, plan.other)]
    gate = nd.gaussian_filter1d(gate, 2.0)
    use = plan.gate[idx] > 0.45
    anchor = np.median(plan.pan[idx[use]]) if use.any() else 0.0
    stable = (
        use.any()
        and np.median(plan.strength[idx[use]]) > 0.65
        and np.percentile(abs(plan.pan[idx[use]] - anchor), 85) < 0.06
    )
    if plan.ref and plan.ref.spatial:
        anchor = plan.ref.center
    width = xp.abs((x[1] - x[0]) - anchor * (x[1] + x[0])) / (2 * m + 1.0e-6)
    stereo = stable and float((m * (width > 0.19)).sum() / (m.sum() + 1.0e-7)) > 0.24
    # Select a local peak in the original (not the smoothed first stem).
    # Keep the long path as a pitch prior and use the first stem's energy
    # to avoid jumping to the accompaniment between notes.
    targeted = timbre.tonal(plan.ref) and not stereo
    lo, hi = 3, int(2850 / BIN)
    bins = xp.arange(k, dtype="f")[None, :]
    hz = bins[:, lo:hi] * BIN
    nearby = xp.abs(12 * xp.log2(hz / base[:, None]))
    local = m[:, lo:hi]
    center = xp.exp(-0.5 * (nearby / 2.7) ** 2)
    if targeted:
        # Excursions are relative to the *current phrase*, independent of
        # the absolute pitch of the reference. Reject isolated bass peaks.
        prior = 0.10 + 0.50 * xp.exp(-0.5 * (nearby / 4.0) ** 2) + 0.40 * clip((11 - nearby) * 0.24)
    else:
        prior = (0.06 + 0.94 * center) * (0.5 + 0.5 * clip((7 - nearby) / 4))
    if stereo:
        prior *= 0.1 + 0.9 * xp.exp(-35 * width[:, lo:hi] ** 2)
    if targeted:
        # Recover a fast register jump even before the phrase tracker catches
        # up. Require an exposed peak, not just a loud bin in a dense chord.
        share0 = local / xp.sqrt((m * m).sum(1, keepdims=True) + 1.0e-6)
        exposed = clip((share0 - 0.42) * 6) * clip(
            (local / (m.max(1, keepdims=True) + 1.0e-6) - 0.6) * 3
        )
        prior = xp.maximum(prior, exposed * 0.74)
    score = local * prior
    peak = xp.argmax(score, axis=1) + lo
    row = xp.arange(n)
    a = m[row, peak]
    left, right = m[row, peak - 1], m[row, peak + 1]
    # Parabolic peak interpolation in log magnitude.
    r = xp.log((a + 1.0e-6) / (right + 1.0e-6))
    l = xp.log((a + 1.0e-6) / (left + 1.0e-6))
    fine = peak.astype("f") + xp.clip(0.5 * (l - r) / xp.maximum(l + r, 0.01), -0.5, 0.5)
    ratio = a / (m.max(1) + 1.0e-6)
    share = a / xp.sqrt((m**2).sum(1) + 1.0e-6)
    step = xp.abs(12 * xp.log2(fine * BIN / base))
    active = clip(nd.maximum_filter1d(gate, 21) * 1.25)
    agree = clip((6 - step) * 0.42)
    confidence = active * agree * clip((ratio - 0.11) * 3.2)
    if targeted:
        # Rescue a missed grace note only when its fundamental is prominent
        # across the whole mix, with no strong subharmonic at half the pitch.
        sub = m[row, xp.rint(fine * 0.5).astype("i")]
        exposed = (
            clip((share - 0.27) * 4.4)
            * clip((ratio - 0.57) * 4)
            * clip((0.75 - sub / (a + 1.0e-6)) * 2.8)
        )
        # A longer phrase neighbourhood is used only to confirm exposed
        # notes, never as an unconditional time mask.
        contextual = xp.asarray(nd_context(plan.gate, idx))
        supporting = xp.maximum(nd.maximum_filter1d(gate, 61), contextual)
        # Isolated calls can fall between phrase detections. A changing
        # tonal peak well above its own local floor can still belong to the
        # solo. Avoid reopening the mask for steady held notes in a rest.
        mean = nd.uniform_filter1d(local, 125, axis=0, mode="nearest")[row, peak - lo]
        peakiness = clip((a / (mean + 1.0e-6) - 1.50) * 0.93)
        burst = peakiness * clip((share - 0.33) * 6) * clip((ratio - 0.61) * 4)
        bright = m[row, xp.minimum(peak * 3, k - 1)] + m[row, xp.minimum(peak * 2, k - 1)]
        burst *= clip((bright / (a + 1.0e-6) - 0.01) * 24)
        burst *= xp.asarray(nd_context(plan.gate, idx, 175))
        confidence = xp.maximum(
            confidence,
            exposed
            * xp.maximum(supporting, burst)
            * xp.maximum(clip((11 - step) / 3), clip((share - 0.4) * 6)),
        )
        confidence = xp.maximum(
            confidence,
            active * clip((share - 0.20) * 4.8) * clip((ratio - 0.28) * 3.5) * clip((9 - step) / 3),
        )
    confidence = nd.maximum_filter1d(confidence, 7)
    check()
    # Separate sustained competing tones from brief pitch excursions.
    power = rms(z)
    owned = clip(1 - power / (m + 1.0e-6))

    def comb(f, level):
        f = f[:, None]
        h = xp.rint(bins / f)
        radius = xp.minimum(2.18 + 0.014 * bins, 0.32 * f)
        dist = xp.abs(bins - h * f)
        weights = clip(1.65 - dist / xp.maximum(radius, 0.85))
        return weights * (h >= 1) * (h <= 36) * level[:, None]

    sharp = comb(fine, confidence)
    coarse = comb(base / BIN, active)
    ridge = xp.maximum(coarse, sharp)
    # A short history retains both sides of a jump and its decaying overtones.
    neighbourhood = nd.maximum_filter1d(ridge, 23, axis=0, origin=5, mode="nearest")
    near = nd.maximum_filter1d(neighbourhood, 3, axis=1)
    crest = m / (nd.uniform_filter1d(m, 21, axis=1) + 1.0e-6)
    tone = clip((crest - 0.72) * 1.1)
    # Avoid identifying a held second part as a grace note on each frame.
    relative = clip((m / (nd.maximum_filter1d(m, 11, axis=1) + 1.0e-6) - 0.37) * 2.0)
    sustained = clip((nd.uniform_filter1d(relative * tone, 115, axis=0) - 0.32) * 2.1)
    partner = comb(xp.maximum(1, rival / BIN), (rival > 0).astype("f"))
    protect = sustained * nd.uniform_filter1d(partner, 39, axis=0) * (1 - owned)
    check()
    emphasis = clip((bins * BIN - 1800) / 2300)
    if targeted:
        # Both the old and the new pitch may ring together. Follow local peaks
        # through the jump, including energy between adjacent harmonic tracks.
        near *= 0.86 + 0.14 * tone
        mask = xp.maximum(0.997 * neighbourhood, near)
        # Keep a decaying partial until its energy is no longer explained
        # by the preceding note. Prevent a new loud attack from inheriting it.
        # A weaker note can coexist with the louder one throughout a trill.
        # Look for a second *short-lived* peak with nearby harmonic support.
        # Exclude sustained orchestra peaks and stationary background tones.
        candidates = m[:, lo:hi]
        baseline = nd.uniform_filter1d(candidates, 111, axis=0)
        salient = clip((candidates / (baseline + 1.0e-6) - 1.24) * 1.2)
        prominent = clip((candidates / (a[:, None] + 1.0e-6) - 0.105) * 4.5)
        exchange = clip((4.2 - nearby) * 0.64) * clip((candidates / (a[:, None] + 1.0e-6) - 0.26) * 2.8)
        strong = xp.maximum(salient * prominent, exchange) * (
            candidates >= nd.maximum_filter1d(candidates, 5, axis=1)
        )
        strong *= clip((xp.abs(hz - fine[:, None] * BIN) - BIN) * 0.04)
        strong *= nd.maximum_filter1d(confidence, 31)[:, None] * clip((8.8 - nearby) / 3.0)
        strong *= 1 - 0.90 * sustained[:, lo:hi] * (1 - 0.5 * salient)
        second = xp.argmax(strong, axis=1) + lo
        secondary = comb(second.astype("f"), strong.max(1))
        both = xp.maximum(ridge, secondary)
        extra = nd.maximum_filter1d(secondary, 31, axis=0, origin=5, mode="nearest")
        mask = xp.maximum(mask, extra * 0.98)
        memory = device.decay(m * both * tone, xp, 0.983)
        tail = clip(1.45 * memory / (m + 1.0e-6) - 0.20)
        mask = xp.maximum(mask, tail * 0.98)
        mask *= 1 - 0.62 * protect * (1 - xp.maximum(sharp, tail))
        spread = nd.maximum_filter1d(neighbourhood, 9, axis=1)
        short = clip((m / (nd.uniform_filter1d(m, 89, axis=0) + 1.0e-6) - 1.1) * 0.64)
        mask = xp.maximum(mask, spread * short * 0.9 * (1 - protect))
        # Brief inharmonic energy (e.g. a blown attack) follows a rapid
        # change in the solo, but an independent held line does not.
        curve = xp.log2(fine) * 12
        jump = nd.maximum_filter1d(curve, 17) - nd.minimum_filter1d(curve, 17)
        turn = nd.maximum_filter1d(confidence * clip((jump - 0.27) * 1.8), 19)
        flux = clip((m / (nd.uniform_filter1d(m, 63, axis=0) + 1.0e-6) - 1.05) * 0.75)
        transient = (
            turn[:, None]
            * flux
            * (1 - 0.94 * sustained)
            * clip((bins * BIN - 0.64 * base[:, None]) / 220)
        )
        mask = xp.maximum(mask, 0.91 * transient)
        # Reserve the underlying chord and percussion. Estimate backing
        # density outside the locally tracked note, including its overtones.
        support = xp.maximum(sharp, coarse)
        purity = (m * m * support).sum(1) / ((m * m).sum(1) + 1.0e-6)
        isolated = nd.gaussian_filter1d(clip((purity - 0.46) * 2.2), 16)[:, None]
        trusted = clip(owned * 1.35 + support * tone * 0.65)
        held = clip((1 - support) * sustained + protect)
        mask *= 1 - (1 - isolated) * (0.64 * held + 0.21 * (1 - held) * (1 - trusted))
        mask *= 0.56 + 0.44 * xp.maximum(isolated, clip(0.80 * tone + trusted))
        # Reassign a narrow peak in a trill even when the fundamental
        # of a simultaneous sustained note briefly dominates the mix.
        mask = xp.maximum(mask, extra * (1 - 0.7 * held) * (1 - 0.22 * (1 - tone)))
        mask = xp.maximum(mask, sharp * (0.97 - 0.13 * (1 - tone)))
        mask = nd.gaussian_filter1d(mask, 2.5, axis=0)
    else:
        mask = xp.maximum(ridge * 0.93, neighbourhood * (0.58 + 0.28 * tone))
        mask = xp.maximum(mask, near * emphasis * (0.36 + 0.36 * owned) * tone)
        mask *= 1 - 0.85 * protect
        mask *= 0.49 + 0.31 * tone + 0.20 * owned
    mask *= clip((18800 - bins * BIN) / 3500)
    mask = nd.gaussian_filter(mask, (1.2, 0.35))
    if stereo:
        fixed = plan.ref is not None and plan.ref.spatial and plan.ref.width < 0.012
        delta = spatial_residual(x, z, m, anchor, mask, active, fixed, xp, nd)
    else:
        if not targeted:
            mono = float((width * m).sum() / (m.sum() + 1.0e-7)) < 0.005
            if mono:
                mask *= emphasis * owned * (0.18 if plan.ref is None else 0.66)
            else:
                mask *= 0.06 + 0.48 * owned + 0.50 * emphasis
        delta = z * mask
    check()
    return lead + device.inverse(delta, len(wave), N, HOP, dev)


def continuous(wave, lead, plan, start, dev):
    """Preserve measured backing through short holes without looping audio."""
    xp, nd, _ = dev
    from app.roles import STEP

    size, hop = 4096, 512
    x = device.transform(wave, size, hop, dev)
    s = device.transform(lead, size, hop, dev)

    def amplitude(z):
        return xp.sqrt(0.5 * (xp.abs(z[0]) ** 2 + xp.abs(z[1]) ** 2))

    def clip(a):
        return xp.clip(a, 0, 1)

    all_mag = amplitude(x)
    bed = amplitude(x - s)
    picked = amplitude(s)
    n, k = bed.shape
    idx = np.minimum(np.rint((start + np.arange(n) * hop) / STEP).astype(int), len(plan.gate) - 1)
    f0 = xp.asarray(plan.f0[idx])[:, None]
    bins = xp.arange(k, dtype="f")[None, :] * dsp.SR / size
    multiple = xp.rint(bins / f0)
    distance = xp.abs(bins - f0 * multiple)
    harmonic = (
        clip(1.6 - distance / (24 + 0.018 * bins))
        * (multiple >= 1)
        * xp.asarray(plan.gate[idx])[:, None]
    )
    harmonic = nd.gaussian_filter1d(harmonic, 2.0, axis=0)
    # Require a backing component in the same band on *both* sides. Use
    # the original complex samples, with one shared coefficient for L and R.
    light = clip((bed / (all_mag + 1.0e-6) - 0.14) * 2.4)
    history = nd.gaussian_filter(bed * light, (4.0, 0.72))
    row = xp.arange(n)
    floor = xp.minimum(history[xp.maximum(row - 12, 0)], history[xp.minimum(row + 12, n - 1)])
    local = nd.gaussian_filter(bed, (1.2, 0.72))
    target = nd.gaussian_filter(picked, (1.2, 0.72))
    hole = clip((1.04 * floor - local) / (target + 1.0e-6))
    amount = hole * (1 - 0.74 * harmonic)
    # Relax wide masks away from the actual harmonic trajectories.
    density = nd.gaussian_filter1d(bed.sum(1) / (all_mag.sum(1) + 1.0e-6), 8)[:, None]
    partial = clip((bed / (all_mag + 1.0e-6) - 0.06) * 2)
    amount = xp.maximum(amount, clip((density - 0.2) * 2.5) * partial * (1 - harmonic) * 0.64)
    # Re-check sustained independent peaks at a finer frequency resolution.
    # A short FFT often spans two neighbouring notes, especially at low F0.
    # Look beyond a vibrato cycle before restoring an adjacent held part.
    neighbourhood = nd.maximum_filter1d(all_mag, 7, axis=1)
    extent = nd.uniform_filter1d(all_mag, 17, axis=1)
    peaks = clip((all_mag / (neighbourhood + 1.0e-6) - 0.39) * 1.95) * clip(
        (all_mag / (extent + 1.0e-6) - 1.28) * 0.81
    )
    held = nd.uniform_filter1d(nd.maximum_filter1d(peaks, 3, axis=1), 37, axis=0)
    narrow = (
        clip(1.8 - distance / (14 + 0.009 * bins))
        * (multiple >= 1)
        * xp.asarray(plan.gate[idx])[:, None]
    )
    visited = nd.maximum_filter1d(narrow, 19, axis=0)
    # Repetition at one pitch (a trill or its echo) is not a held
    # accompaniment. Check both absolute level stability and spatial phase.
    level = nd.gaussian_filter(all_mag, (1.4, 0.9))
    floor = nd.minimum_filter1d(level, 29, axis=0)
    ceiling = nd.maximum_filter1d(level, 29, axis=0)
    constant = clip((floor / (ceiling + 1.0e-6) - 0.29) * 2.95)
    sign = x[0] * x[1].conj() / (all_mag * all_mag + 1.0e-6)
    coh = xp.hypot(
        nd.uniform_filter1d(sign.real, 29, axis=0), nd.uniform_filter1d(sign.imag, 29, axis=0)
    )
    constant *= clip((coh - 0.40) * 2.3)
    unrelated = clip((held - 0.50) * 3.45) * (1 - visited) * constant
    amount = xp.maximum(amount, unrelated)
    if plan.confidence is not None:
        # When there is no matching onset or timbre, back away gradually.
        # A sustained chord is more likely to be backing than a short glide.
        uncertain = 1 - xp.asarray(plan.confidence[idx])[:, None]
        stationary = clip((held - 0.35) * 2.35)
        amount = xp.maximum(amount, uncertain * (0.12 + 0.53 * stationary))
    gain = nd.gaussian_filter(amount, (1.25, 0.50))
    return lead - device.inverse(s * gain, len(wave), size, hop, dev)
