"""Exercise CPU retry, cancellation and strength independently of the hardware."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from app import device, dsp, engine, roles


def run():
    wave = np.zeros((dsp.SR * 2 + 193, 2), "f")
    t = np.arange(len(wave)) / dsp.SR
    wave[:] = (0.16 * np.sin(2 * np.pi * 660 * t))[:, None]

    def check(*args):
        pass

    options = dict(mode="melody", noise=0, start=0, seconds=0, strength=100)
    plan = roles.decide(roles.scan(wave, False, check, check), check)

    def estimate(s):
        return roles.render(wave, plan, 0, s, check, device.CPU, True)[0]

    full = estimate(1.0)
    assert full.std() > 0.02 and not estimate(0.0).any()
    assert np.allclose(estimate(0.5), full * 0.5)
    fake_gpu = object()
    real_render = roles.render
    with TemporaryDirectory(dir=dsp.ROOT / "runtime/tmp") as name:
        for exc in (engine.Cancelled(), RuntimeError("simulated CUDA failure")):
            called = []

            def render(*args, **kwargs):
                called.append(args[5])
                if args[5] is fake_gpu:
                    raise exc
                return real_render(*args, **kwargs)

            def release(dev):
                assert dev is fake_gpu

            folder = Path(name) / type(exc).__name__
            folder.mkdir()
            with (
                patch.object(device, "gpu", return_value=(fake_gpu, "test")),
                patch.object(device, "release", side_effect=release) as free,
                patch.object(roles, "render", side_effect=render),
            ):
                try:
                    _, record = engine.process(
                        dsp.ROOT / "app/duet.wav",
                        folder,
                        "test.wav",
                        "12345678",
                        dict(options, seconds=2),
                        check,
                        check,
                        folder,
                    )
                except engine.Cancelled:
                    assert isinstance(exc, engine.Cancelled) and called == [fake_gpu]
                else:
                    assert isinstance(exc, RuntimeError) and called == [fake_gpu, device.CPU]
                    assert record["device"] == "CPU" and "simulated" in record["deviceNote"]
                free.assert_called_once_with(fake_gpu)
    print("Strength, CPU retry, cancellation and release OK")


if __name__ == "__main__":
    run()
