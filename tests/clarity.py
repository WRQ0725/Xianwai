"""Check detail recovery, stereo image, solo rests and the 0% bypass."""

import numpy as np

from app import ai, detail, device, dsp


def run():
    t = np.arange(2 * dsp.SR + 101) / dsp.SR

    def note(hz):
        return np.sin(t[:, None] * (2 * np.pi * hz)).astype("f")

    bed = (0.08 * note(483) + 0.04 * note(2710) + 0.035 * note(6540) + 0.012 * note(9780)) * np.array(
        [[1.0, 0.62]], "f"
    )
    solo = (0.15 * note(2175) + 0.06 * note(4350) + 0.04 * note(8700)) * np.ones((1, 2), "f")
    mix = bed + solo
    # Simulate a mask that removed too much of the harmonic structure.
    dull = 0.08 * note(483) * np.array([[1.0, 0.62]], "f") + 0.42 * (
        bed - 0.08 * note(483) * np.array([[1.0, 0.62]], "f")
    )

    def evaluate(dev):
        def st(v):
            return device.transform(v, 2048, 512, dev)

        x = st(mix)
        trust = dev[0].ones((x.shape[1], 1), dtype="f")

        def process(y, a, p, amt=1.0):
            z = detail.restore(x, st(mix - y), st(a), st(p), trust, dev, amt)
            return device.host(device.inverse(x - z, len(mix), 2048, 512, dev))

        restored = process(dull, solo, bed)
        assert np.isfinite(restored).all()
        assert np.std(restored - bed) < np.std(dull - bed) * 0.74
        assert abs(restored[:, 0] * 0.62 - restored[:, 1]).max() < 1.0e-4
        assert abs(process(dull, solo, bed, 0.5) - 0.5 * (restored + dull)).max() < 2.0e-6
        assert abs(process(dull, solo, bed, 0) - dull).max() < 1.0e-6
        assert abs(process(mix, solo * 0, mix) - mix).max() < 1.0e-6
        assert abs(process(bed * 0, solo * 0.91, solo)).max() < 1.0e-6
        prior = np.column_stack((solo, np.ones(len(t), "f"), bed))
        old = ai.fuse(mix, solo, prior[:, :3], 1.0, dict(heads={}, match=0.98), dev)
        out = ai.fuse(mix, solo, prior, 1.0, dict(heads={}, match=0.98, clarity=0), dev)
        assert np.max(abs(old - out)) < 1.0e-6
        return restored

    baseline = evaluate(device.CPU)
    dev, _ = device.gpu()
    if dev:
        try:
            assert np.max(abs(evaluate(dev) - baseline)) < 1.0e-4
        finally:
            device.release(dev)
    noise = np.random.default_rng(4).normal(0, 0.001, (dsp.SR * 2, 2)).astype("f")
    assert dsp.denoise(noise, 0.8, 1.0).std() < 0.95 * noise.std()
    print(
        "High partials, no-boost on untouched audio, exposed solo, stereo and bypass OK",
        "CPU + CUDA" if dev else "CPU",
    )


if __name__ == "__main__":
    run()
