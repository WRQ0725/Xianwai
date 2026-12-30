"""Optional integration test using the demonstration track and real CUDA weights."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from app import engine
from tests import ROOT


def run():
    with TemporaryDirectory(dir=ROOT / "runtime/tmp") as d:
        folder = Path(d)
        options = dict(
            mode="melody",
            start=0,
            seconds=10,
            strength=96,
            noise=20,
            neural=True,
            clarity=100,
            reference="mix",
            refStart=0,
            refSeconds=10,
        )
        dest, rec = engine.process(
            ROOT / "app/duet.wav",
            folder,
            "demo.wav",
            "abcdef12",
            options,
            lambda *a: None,
            lambda: None,
            folder,
        )
        assert rec["neural"]["enabled"], rec["neural"].get("reason")
        for stem in engine.STEMS:
            x, sr = sf.read(dest / (stem + ".wav"))
            assert len(x) == sr * 10 and np.isfinite(x).all()
        print(rec["device"], rec["neural"]["heads"])


if __name__ == "__main__":
    run()
