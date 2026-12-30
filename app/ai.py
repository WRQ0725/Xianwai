"""Bridge to the local PyTorch environment and phase-aware stereo fusion."""

import json
import os
import shutil
import subprocess
import time

import numpy as np

from app import detail, device, dsp, phrasing, roles

ROOT = dsp.ROOT
EXE = ROOT / "runtime/neural/Scripts/python.exe"
if not EXE.is_file():
    EXE = ROOT / "runtime/neural/python.exe"


def autoref(mix, plan, check):
    # One continuous, high-activity phrase. Keep the first-pass lead, not
    # the original mixture, as the query for unsupervised instrument jobs.
    count = min(len(plan.gate), round(10 * dsp.SR / roles.STEP))
    score = np.convolve(np.square(plan.gate), np.ones(count), mode="valid")
    start = int(np.argmax(score)) * roles.STEP
    start = min(start, max(0, len(mix) - 10 * dsp.SR))
    wave = np.asarray(mix[start : start + 10 * dsp.SR])
    lead, _ = roles.render(wave, plan, start, 1.0, check, device.CPU, refine=True)
    return start, lead


def prepare(mix, folder, plan, kind, update, check, clarity=100):
    if not EXE.is_file() or os.getenv("XIANWAI_DEVICE", "").lower() == "cpu":
        return None, dict(enabled=False, reason="未安装 AI 运行环境或已选择 CPU")
    if len(mix) < dsp.SR or shutil.disk_usage(folder).free < 70 * len(mix) + 20_000_000:
        return None, dict(enabled=False, reason="音频不足一秒或磁盘空间不足")
    auto_start = None
    if kind == "none":
        update(42, "从首轮主旋律中选取参考乐句")
        start, lead = autoref(mix, plan, check)
        if np.max(np.abs(lead)) < 1.0e-5:
            return None, dict(enabled=False, reason="没有找到足够清晰的参考乐句")
        lead.tofile(folder / "reference.raw")
        auto_start = round(start / dsp.SR, 3)
    check()
    update(43, "AI · 比较参考音色与 53 路候选声部")
    runtime = ROOT / "runtime"
    env = os.environ.copy()
    env.update(
        TMP=str(runtime / "tmp"),
        TEMP=str(runtime / "tmp"),
        TMPDIR=str(runtime / "tmp"),
        TORCH_HOME=str(runtime / "cache/torch"),
        CUDA_CACHE_PATH=str(runtime / "cache/cuda"),
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    opts = dict(cwd=ROOT, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log = folder / "inference.log"
    try:
        with log.open("wb") as out, log.open("rb") as progress:
            command = [str(EXE), "-B", "-m", "app.neural.worker", str(folder.resolve())]
            if clarity:
                command.append("--detail")
            proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, **opts)
            try:
                while proc.poll() is None:
                    check()
                    for line in progress:
                        pair = line.split()
                        if len(pair) == 2 and all(i.isdigit() for i in pair):
                            j, total = map(int, pair)
                            update(44 + 19 * j / total, f"AI · 重叠分离全频声部 · {j} / {total}")
                    time.sleep(0.18)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        if proc.returncode:
            lines = log.read_text(encoding="utf8", errors="replace").strip().splitlines()
            reason = (lines[-1] if lines else f"AI 进程退出 {proc.returncode}")[:220]
            return None, dict(enabled=False, reason=reason)
        meta = json.loads((folder / "neural.json").read_text(encoding="utf8"))
        meta.update(
            device="CUDA", reference=kind if kind != "none" else "firstPass", autoStart=auto_start
        )
        cols = 9 if meta.get("registerHeads") else 5 if meta.get("backingHeads") else 3
        meta["clarity"] = clarity if cols >= 5 else 0
        prior = folder / "prior.raw"
        if prior.stat().st_size != 4 * cols * len(mix):
            return None, dict(enabled=False, reason="AI 声部时长不匹配")
        return np.memmap(prior, mode="r", dtype="f", shape=(len(mix), cols)), meta
    except OSError as exc:
        return None, dict(enabled=False, reason=str(exc)[:220])


def fuse(wave, lead, prior, strength, meta, dev):
    """Use the full-band neural prior even where the pitch tracker loses f0.
    Keep the original complex stereo image in each time-frequency cell.
    """
    xp, nd, _ = dev

    def st(x):
        return device.transform(x, 2048, 512, dev)

    def power(z):
        return nd.gaussian_filter(xp.mean(xp.abs(z) ** 2, axis=0), (0.90, 0.52))

    def ratio(y):
        a = power(y)
        return a / (a + power(x - y) + 1.0e-8)

    x = st(wave)
    target = st(prior[:, :2])
    ai = ratio(target)
    z = st(lead)
    old = ratio(z)
    neural = nd.gaussian_filter(xp.clip((ai - 0.10) * 1.34, 0, 1), (0.86, 0.47))
    combined = 1.0 - (1 - neural) * (1 - old * (0.21 + 0.79 * xp.clip(ai * 3, 0, 1)))
    ix = np.minimum(np.arange(x.shape[1]) * 512, len(wave) - 1)
    trust = xp.asarray(prior[ix, 2]).clip(0, 1)[:, None]
    # A broad strings prediction may represent the entire section. Require
    # evidence from the solo contour for those bins, especially in unison.
    group = {"strings", "bowed_strings", "violin", "viola", "cello", "double-bass"}
    if group.intersection(meta["heads"]):
        combined = combined * (0.16 + 0.84 * xp.clip(old * 2.0, 0, 1))
    trust *= min(1.0, meta["match"] / 0.55)
    estimate = z * (1.0 - trust) + x * (trust * combined)
    del z, ai, old, neural, combined
    if prior.shape[1] >= 5 and meta.get("clarity", 0):
        estimate = detail.restore(
            x, estimate, target, st(prior[:, 3:5]), trust, dev, meta["clarity"] / 100
        )
    if prior.shape[1] == 9:
        estimate = phrasing.reconcile(
            x, estimate, target, st(prior[:, 5:7]), st(prior[:, 7:9]), trust, dev
        )
    return device.host(device.inverse(estimate, len(wave), 2048, 512, dev)) * strength


def stabilize(wave, bed):
    # Compare a 10 ms energy envelope with the local trend on both sides.
    # Only treat changes in relative attenuation also audible in the bed.
    from scipy import ndimage as ndi

    hop = 44

    def level(y):
        v = y[: len(y) // hop * hop].reshape(-1, hop * 2)
        power = np.mean(v * v, axis=1)
        return 10 * np.log10(ndi.gaussian_filter1d(power, 3.9) + 1.0e-9)

    x = level(wave)
    b = level(bed)

    def bend(levels):
        # Preserve one-way decays, crescendos and real attacks.
        long = ndi.gaussian_filter1d(levels, 9.0)
        before = ndi.shift(long, 20, order=0, mode="nearest")
        after = ndi.shift(long, -20, order=0, mode="nearest")
        return np.clip(levels, np.minimum(before, after), np.maximum(before, after)) - levels

    diff = bend(b)
    change = bend(b - x)
    comp = np.sign(diff) * np.clip(np.minimum(abs(diff), np.sign(diff) * change) - 0.55, 0, 3.6) * 0.94
    comp *= np.clip((x - b - 2.0) / 6.0, 0, 1) * np.clip((b + 69) / 12, 0, 1)
    delta = ndi.gaussian_filter1d(comp, 3.0)
    g = np.interp(np.arange(len(bed)), hop * np.arange(len(delta)) + hop // 2, delta).astype("f")
    return np.exp(g * (np.log(10.0) / 20.0)).astype("f")[:, None]


def smooth_track(mix, parts, check, intervals=()):
    """In-place continuous pass on the assembled stereo bed, with unmodified
    context on both sides. Return any change to the lead for consistency.
    """
    n = len(mix)
    step = 4000 * 44
    context = 128 * 44
    history = None
    peak = 0.0
    for i in range(0, n, step):
        check()
        end = min(n, i + step)
        a, b = max(i - context, 0), min(end + context, n)
        view = parts[i:end]
        bed = parts[i:b, :2]
        if history is not None:
            bed = np.concatenate((history, bed))
        history = view[-context:, :2].copy()
        gain = stabilize(mix[a:b], bed)[i - a : end - a]
        delta = view[:, :2] * (gain - 1.0)
        for left, right in intervals:
            lo = max(i, int(np.ceil(left * dsp.SR)))
            hi = min(end, int(np.floor(right * dsp.SR)) + 1)
            if lo < hi:
                delta[lo - i : hi - i] = 0.0
        view[:, :2] += delta
        view[:, 2:] -= delta
        peak = max(peak, float(np.max(np.abs(view))))
    return peak
