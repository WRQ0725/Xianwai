"""A second, lower-register analysis reconciles fast solo notes with the
independent orchestral estimate. Work on the original complex stereo bins.
"""

from app import dsp


def reconcile(mix, lead, target, lower, rival, trust, dev):
    xp, nd, _ = dev

    def clip(x):
        return xp.clip(x, 0.0, 1.0)

    def power(v):
        return nd.gaussian_filter(xp.mean(xp.abs(v) ** 2, axis=0), (0.84, 0.60))

    def blur(v, s):
        return nd.gaussian_filter1d(v, s, axis=0)

    eps = 1.0e-8
    p = power(mix)
    base = power(target)
    q = power(lower)
    orig = xp.sqrt(base / (p + eps))
    alt = xp.sqrt(q / (p + eps))
    # Do not assume that every other instrument estimate is exclusive.
    # A convincing competitor both matches the original phase and explains
    # more local power than the narrow target at the lower register.
    other = clip(1.0 - power(mix - rival) / (p + eps))
    rival_gain = clip((other - 0.16) * 1.7)
    target_lock = clip((orig - 0.29) * 2.8) * 0.7 + clip((alt - 0.12) * 2.7) * 0.7
    protect = clip(1.0 - target_lock)
    # When the timbre match drops, a free-running melody tracker may seize
    # an orchestral line. Require positive solo evidence during hand-offs.
    takeover = (1.0 - trust) * clip(1.12 - 1.95 * orig) * clip(1.15 - 2.1 * alt)
    # If the evidence in the original register is strong, do not
    # reintroduce it just because the transposed pass cannot hear it.
    protect *= clip((0.71 - orig) * 3.1)
    competing = nd.gaussian_filter(rival_gain * protect, (1.45, 0.65))

    def body(z):
        return blur(z[:, 4:165].sum(1, keepdims=True), 10.0)

    # A single trace in an otherwise silent backing estimate should
    # never pull a low solo back into the accompaniment.
    ensemble = clip((body(power(rival)) / (body(p) + eps) - 0.018) * 11.0)
    hold = xp.maximum(competing, 0.96 * takeover) * (0.04 + 0.96 * ensemble)
    lead *= 1.0 - hold

    # Keep the level of groups present under the melody. Two independent
    # residuals cap how much of a loss may be attributed to the selection
    # mask. Apply only a smooth gain to surviving backing, never to silence.
    bed = mix - lead
    remain = power(bed)
    energy = xp.minimum(p, xp.minimum(power(mix - target), power(mix - lower)))

    def envelope(z):
        return blur(nd.uniform_filter1d(z, 25, axis=1), 9.0)

    evidence = envelope(energy)
    played = envelope(remain)
    local = xp.sqrt(evidence / (played + eps))
    presence = clip((played / (envelope(p) + eps) - 0.045) * 7.0)
    regain = clip((local - 1.025) * 2.25) * 0.39 * presence
    headroom = clip(1.1 - 1.05 * xp.sqrt(remain / (p + eps)))
    headroom = nd.gaussian_filter(headroom, (2.0, 1.1))
    lead -= bed * regain * headroom * clip((0.75 - orig) * 2.2)
    del evidence, played, presence, regain, headroom, bed, energy, remain, local

    # Inspect what survived both separation and brightness recovery.
    # Ratios are only used for the mask. The re-pitched samples are never
    # mixed into either exported track.
    bins = xp.arange(p.shape[1], dtype="f")[None, :]
    hz = bins * (dsp.SR / 2048)
    band = slice(45, 162)
    total = p[:, 4:430].sum(1, keepdims=True)
    dominant = clip(p[:, band] / (total + eps) * 32.0)
    independent = clip(1.17 - 1.38 * other[:, band])
    leak = power(mix - lead)[:, band] / (p[:, band] + eps)
    seed = dominant * independent * clip((alt[:, band] - 0.008) * 12.0) * clip(leak * 12.0)
    # Avoid confusing overtones of a low solo or a bowed section with
    # a new, independent high note. Look for a stronger lower register.
    bass = nd.maximum_filter1d(p[:, :45], 3, axis=1).max(1, keepdims=True)
    high = p[:, band].max(1, keepdims=True)
    register = clip(4.2 * high / (bass + high + eps) - 0.38)
    # A low flute's harmonic stack is not a second exposed solo.
    # Use the candidate's own register, independently of the orchestra.
    top = q[:, band].max(1, keepdims=True)
    bottom = q[:, 5 : band.start].max(1, keepdims=True)
    ratio = top / (top + bottom + eps)
    overtone = clip((blur(ratio, 6.0) - 0.38) * 3.2)
    jump = clip((top / (base[:, band].max(1, keepdims=True) + eps) - 1.1) * 0.75)
    bypass = blur(nd.maximum_filter1d(jump, 17, axis=0), 5.0)
    seed *= xp.maximum(register, bypass)
    likely = seed.max(1, keepdims=True)
    connected = blur(nd.maximum_filter1d(likely, 23, axis=0), 6.0)
    activity = clip((connected - 0.10) * 3.3) * clip((trust - 0.13) * 2.8)
    activity *= xp.maximum(overtone, bypass)
    # A short window can split rapid grace notes over two or three peaks.
    # Expand only in their local frequency neighbourhood.
    ridge = clip((alt - 0.014) * 9.0) * clip(1.22 - 1.6 * other)
    ridge *= clip((hz - 810.0) / 300.0)
    ridge = nd.maximum_filter(ridge, (3, 3))
    ridge = nd.gaussian_filter(ridge, (0.95, 0.60))
    focus = nd.maximum_filter(seed, (7, 5))
    local = nd.gaussian_filter(clip(focus * 4.0), (1.35, 0.82))
    ridge[:, band] = xp.maximum(ridge[:, band], local * independent)
    # A flute can jump into its next register within a single analysis
    # frame. Track the strongest surviving peak, including its odd
    # overtones when the dominant peak is the second harmonic.
    index = band.start + xp.argmax(seed * xp.sqrt(p[:, band]), axis=1)
    rows = xp.arange(len(p))
    left, center, right = (p[rows, index + j] for j in (-1, 0, 1))
    shift = 0.5 * (right - left) / xp.maximum(2.0 * center - left - right, eps)
    pitch = (index.astype("f") + xp.clip(shift, -0.5, 0.5))[:, None]
    multiple = xp.rint(2.0 * bins / pitch) * 0.5
    distance = xp.abs(bins - pitch * multiple)
    partial = clip((3.6 + multiple * 1.55 - distance) * 0.6) * (multiple >= 1.5) * (multiple <= 13.0)
    partial *= clip(likely * 3.0)
    partial = nd.maximum_filter1d(partial, 7, axis=0)
    partial = nd.gaussian_filter(partial, (1.25, 0.86)) * clip(1.19 - other * 1.32)
    ridge = xp.maximum(ridge, partial)
    remove = clip(1.35 * ridge) * activity
    lead += (mix - lead) * remove
    return lead
