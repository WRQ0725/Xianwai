"""Recover accompaniment detail using the mix, the separated bed and a
separate estimate of the backing families. Shared gains preserve stereo.
"""

from app import dsp


def restore(x, lead, target, backing, trust, dev, mix_in=1.0):
    """Return a corrected complex lead. Only modify the portion supported by
    the user setting and the continuous timbre confidence for the current frame.
    """
    if not mix_in:
        return lead
    xp, nd, _ = dev

    def clip(y):
        return xp.clip(y, 0, 1)

    def power(z):
        return nd.gaussian_filter(xp.mean(xp.abs(z) ** 2, axis=0), (0.95, 0.64))

    eps = 1.0e-8
    # For speed, only analyse the upper midrange and treble.
    first = 64
    high = slice(first, None)
    mix = x[:, :, high]
    y = mix - lead[:, :, high]
    a = target[:, :, high]
    r = mix - a
    p = backing[:, :, high]
    orig = power(mix)
    bg = power(y)
    res = power(r)
    tg = power(a)
    support = clip((res - power(r - p)) / (res + eps))
    share = res / (res + tg + eps)
    hz = xp.arange(first, x.shape[2], dtype="f") * (dsp.SR / 2048)
    amount = clip((hz - 1500.0) / 3100.0)
    amount = amount * amount * (3.0 - 2.0 * amount)

    # The old estimate must actually contain backing in the neighbourhood.
    # Reject false positives during exposed solo or long rests.
    def contour(z):
        return nd.gaussian_filter1d(z[:, :340].sum(1), 7.0)[:, None]

    alive = clip((contour(bg) / (contour(res) + 1.0e-6) - 0.02) * 4.0)
    # The residual carries phase information that a real mask on the
    # mixture cannot preserve. Only allow it where there is corroboration.
    visible = clip((contour(res * support) / (contour(res) + 1.0e-6) - 0.08) * 2.3)
    confidence = clip((share - 0.018) * 4.6)
    agreed = nd.gaussian_filter(clip(support * 1.7), (2.3, 1.35))
    # A large discrepancy between a residual and the existing bed is
    # often a trace of the foreground. Require local corroboration too.
    measured = clip(bg * 3.0 / (res + eps))
    confidence = confidence * (0.27 + 0.73 * agreed) * (measured + 0.4 * agreed * (1.0 - measured))
    take = clip((res / (bg + eps) - 0.94) * 2.0)
    wet = nd.gaussian_filter(confidence * take, (1.1, 0.55)) * amount * trust * alive * visible
    movement = wet * (r - y)
    change = power(movement)
    headroom = xp.sqrt((bg * 0.22 + power(p) * 0.20 + eps) / (change + eps))
    result = y + movement * clip(headroom)
    # Compensate for missing upper partials locally. The ceiling is
    # derived from the observed mix, and applies identically to L and R.
    have = power(result)
    missing = clip(1.0 - have / (orig + eps))
    budget = clip(xp.sqrt(orig / (have + eps)) - 1.0)
    lift = xp.minimum(budget, missing * (0.65 + 0.20 * agreed))
    lift = nd.gaussian_filter(lift * clip(share * 7.0), (2.5, 1.5)) * amount * alive * trust
    # Limit the change in any one band, even when the residual and
    # the background estimate both contain the same solo overtones.
    delta = result * (1.0 + lift) - y
    bound = xp.sqrt((bg * (0.23 + 0.35 * visible) + eps) / (power(delta) + eps))
    protected = y + delta * clip(bound)

    # Broad, slowly varying spectral balance. Compare against the estimated
    # remaining signal, not the original treble dominated by the solo.
    def smooth(z):
        return nd.gaussian_filter1d(nd.uniform_filter1d(z, 65, axis=1), 8.0, axis=0)

    room = clip(xp.sqrt(smooth(res) / (smooth(bg) + eps)) - 1.0)
    shelf = room * 0.38 * amount * alive * trust
    soft = nd.gaussian_filter(clip(share * 3.0), (1.8, 2.0))
    ceiling = clip(xp.sqrt(orig / (power(protected) + eps)) - 1.0)
    lead[:, :, high] -= mix_in * (protected * (1.0 + xp.minimum(shelf * soft, ceiling)) - y)
    return lead
