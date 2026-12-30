"""Disk-backed decoding, overlapped inference and streaming 24-bit WAV export."""

import json
import re
import shutil
import subprocess
import time
from contextlib import ExitStack, suppress
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf

from app import ai, device, dsp, roles

SR = dsp.SR
MODES = {"auto": "智能识别", "voice": "人声", "melody": "主旋律", "violin": "独奏小提琴"}
OUTPUT = dsp.ROOT / "output"
STEMS = ("原曲", "伴奏", "主声部")
MAX_SAMPLES = (2**32 - 1024) // 6
FORMATS = (
    "aac,ac3,aiff,ape,asf,avi,caf,flac,flv,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,"
    "mp3,mpeg,mpegts,ogg,opus,wav,w64,wv,amr,ogg"
)


class Cancelled(Exception):
    pass


def safe_title(name):
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(name).stem)[:66].strip(" .")
    return title or "未命名"


def decode(source, folder, start, seconds, check, reference=False):
    target = folder / ("reference.raw" if reference else "mix.raw")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        FORMATS,
    ]
    if start:
        command.extend(["-ss", str(start)])
    command.extend(["-i", str(source), "-map", "0:a:0", "-vn", "-sn", "-dn"])
    if seconds:
        command.extend(["-t", str(seconds)])
    command.extend(["-ar", str(SR), "-ac", "2", "-f", "f32le", "-y", str(target)])
    with open(folder / "decode.log", "wb") as err:
        p = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=err,
            cwd=folder,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            while p.poll() is None:
                time.sleep(0.18)
                check()
                if target.exists() and target.stat().st_size > MAX_SAMPLES * 8:
                    raise ValueError("音频超过单个 WAV 的容量，请指定较短时间范围。")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    if p.returncode or not target.exists() or target.stat().st_size < 8 * 128:
        raise ValueError("没有读到可用音轨。请检查文件格式、音频流和起始秒数。")
    n = target.stat().st_size // 8
    if n > MAX_SAMPLES or shutil.disk_usage(folder).free < n * 34 + 20_000_000:
        raise ValueError("WAV 过大或项目盘空间不足，请缩短处理范围。")
    return target, n


def process(source, temp, name, job_id, options, update, check, dest=OUTPUT):
    begin = time.monotonic()
    update(3, "读取第一条音频流")
    decoded, n = decode(source, temp, options["start"], options["seconds"], check)
    mix = np.memmap(decoded, dtype="float32", mode="r", shape=(n, 2))
    try:
        ref = None
        kind = options.get("reference", "none")
        if kind != "none":
            update(6, "学习参考片段中的独奏音色")
            src = temp / "reference.bin" if kind in ("file", "guide") else source
            try:
                path, count = decode(src, temp, options["refStart"], options["refSeconds"], check, True)
            except ValueError as exc:
                raise ValueError("无法读取参考片段，请检查起点、时长和音频格式。") from exc
            if kind == "guide":
                if abs(count - n) > 0.35 * SR:
                    raise ValueError(
                        "同步旋律与处理范围长度不符。请对齐原曲起点和结尾，休止处保留静音。"
                    )
                guide = np.memmap(path, mode="r", dtype="f", shape=(count, 2))
                try:
                    ref = roles.melody_guide(guide, options["mode"] == "violin", check, update)
                finally:
                    guide._mmap.close()
            else:
                clip = np.fromfile(path, dtype="f").reshape(count, 2)
                ref = roles.reference(
                    clip,
                    kind,
                    options["mode"] == "violin",
                    check,
                    allow_unpitched=bool(options.get("neural")),
                )
        return render(mix, temp, name, job_id, options, update, check, dest, begin, ref)
    finally:
        mix._mmap.close()


def free_device(dev):
    # A cancelled job or a disconnected GPU must not block CPU fallback.
    with suppress(Exception):
        device.release(dev)


def render(mix, temp, name, job_id, options, update, check, dest, begin, ref=None):
    n = len(mix)
    mode = options["mode"]
    strength = options["strength"] / 100
    noise = options["noise"] / 100
    score = None
    cached = None
    if mode == "auto" and (ref is not None or options.get("reference", "none") != "none"):
        mode = "melody"
    if mode == "auto":

        def probe(i, m):
            check()
            update(8 + 7 * i / m, f"判断人声与器乐 · {i + 1} / {m}")

        mode, score, cached = dsp.choose_route(mix, probe)
    intervals = [(a - options["start"], b - options["start"]) for a, b in options.get("protect", [])]
    plan = None
    if mode != "voice":
        observations = roles.scan(mix, mode == "violin", check, update)
        update(41, "比较乐句、重复音型与休止")
        plan = roles.decide(observations, check, ref, intervals)
        del observations
    block = dsp.MDX_N if mode == "voice" else 16 * SR
    overlap = int((0.72 if mode == "voice" else 2) * SR)
    neural = None
    prior = None
    kind = options.get("reference", "none")
    use_ai = bool(plan and strength and options.get("neural") and kind != "guide")
    clarity = options.get("clarity", 100) if use_ai else 0
    if use_ai:
        block = 1376 * dsp.HOP
        overlap = block // 2
    starts = [0]
    while starts[-1] + block < n:
        starts.append(starts[-1] + block - overlap)
    crossfade = (np.sin(np.linspace(0, np.pi / 2, overlap, dtype="f")) ** 2)[:, None]
    peak = 1e-8
    core = temp / "separated.raw"
    contour = []
    energy = np.zeros(3)
    last = None
    dev = device.CPU
    backend = "CPU"
    fallback = None
    with ExitStack() as resources, core.open("wb") as sink:
        if use_ai:
            prior, neural = ai.prepare(mix, temp, plan, kind, update, check, clarity)
            if prior is not None:
                resources.callback(prior._mmap.close)
            elif kind in ("mix", "file") and ref is None:
                raise ValueError("AI 未匹配目标音色，请换用另一段独奏参考。")
            else:
                update(63, "AI 未启用，继续使用乐句跟踪")
        if plan:
            update(64 if use_ai else 42, "检查 CUDA · 首次使用需编译频谱处理程序")
            gpu, detail = device.gpu()
            if gpu is not None:
                dev = gpu
                backend = "CUDA · " + detail
                resources.callback(free_device, gpu)
            else:
                fallback = detail

        def separate_instrument(wave, offset, backend_dev):
            amount = 1.0 if prior is not None else strength
            lead, track = roles.render(wave, plan, offset, amount, check, backend_dev, refine=True)
            if prior is not None:
                check()
                lead = ai.fuse(
                    wave, lead, prior[offset : offset + len(wave)], strength, neural, backend_dev
                )
            return lead, track

        for j, i in enumerate(starts):
            check()
            base = 65 if use_ai else 44 if plan else 16
            update(
                base + (81 - base) * j / len(starts),
                f"{backend} · 提取{MODES[mode]} · {j + 1} / {len(starts)}",
            )
            wave = np.asarray(mix[i : i + block])
            if not np.isfinite(wave).all():
                raise ValueError("音频包含无效采样值。")
            if plan:
                try:
                    lead, track = separate_instrument(wave, i, dev)
                    if not np.isfinite(lead).all():
                        raise ArithmeticError("非有限采样")
                except Cancelled:
                    raise
                except Exception as exc:
                    if dev is device.CPU:
                        raise
                    fallback = (type(exc).__name__ + " " + str(exc))[:180]
                    backend = "CPU"
                    dev = device.CPU
                    update(base + (81 - base) * j / len(starts), "CUDA 不可用，改用 CPU 继续当前片段")
                    check()
                    lead, track = separate_instrument(wave, i, dev)
            else:
                lead, track = dsp.separate(wave, mode, strength, check, cached)
            check()
            bed = dsp.denoise(wave - lead, noise, clarity / 100 if prior is not None else 0.0)
            # Preserve the actual samples, including ambience. Fade outside the
            # marked interval only, even for a region straddling two blocks.
            for a, b in intervals:
                if b * SR < i - 0.04 * SR or a * SR > i + len(wave) + 0.04 * SR:
                    continue
                t = (i + np.arange(len(wave))) / SR
                mixout = np.clip(np.maximum(a - t, t - b) / 0.04, 0, 1)
                mixout = (0.5 - 0.5 * np.cos(np.pi * mixout)).astype("f")[:, None]
                bed = bed * mixout + wave * (1 - mixout)
                lead *= mixout
            part = np.concatenate([bed, lead], axis=1)
            end = len(wave) if j == len(starts) - 1 else block - overlap
            if last is not None:
                part[:overlap] = last + (part[:overlap] - last) * crossfade
            last = part[end:].copy()
            if track is not None:
                pitches, gates = track
                for f in range(0, len(pitches), 8):
                    if f * dsp.HOP < end:
                        contour.append(
                            [
                                round((i + f * dsp.HOP) / SR, 3),
                                round(float(pitches[f]), 1),
                                round(float(gates[f]), 3),
                            ]
                        )
            if not np.isfinite(part).all():
                raise RuntimeError("分离结果出现非数值，请尝试更换模式。")
            peak = max(peak, float(np.max(np.abs(part[:end]))), float(np.max(np.abs(wave[:end]))))
            part[:end].tofile(sink)
    check()
    if neural and neural["enabled"]:
        update(81, "复查分离引起的短时音量起伏")
        parts = np.memmap(core, mode="r+", dtype="f", shape=(n, 4))
        try:
            peak = max(peak, ai.smooth_track(mix, parts, check, intervals))
            neural["transientRepair"] = True
            neural["ensembleProtection"] = bool(neural.get("registerHeads"))
            parts.flush()
        finally:
            parts._mmap.close()
    # Apply a single attenuation factor to all three tracks. No per-block AGC.
    gain = min(1.0, 0.985 / peak)
    assert core.stat().st_size == n * 16
    stage = temp / "export"
    stage.mkdir()
    bars = np.zeros((3, 960), "f")
    with core.open("rb") as src:
        tracks = []
        try:
            for t in STEMS:
                tracks.append(
                    sf.SoundFile(
                        str(stage / f"{t}.wav"), mode="w", samplerate=SR, channels=2, subtype="PCM_24"
                    )
                )
            for k in range(0, n, SR * 4):
                check()
                update(82 + 16 * k / n, "写入 24 位无损音轨")
                buf = np.fromfile(src, dtype="f", count=SR * 4 * 4).reshape(-1, 4)
                waves = (mix[k : k + len(buf)], buf[:, :2], buf[:, 2:])
                # Accumulate peaks on one exact timeline for synchronized scrubbing.
                steps = (np.arange(k, k + len(buf), dtype=np.int64) * 960) // n
                changes = np.r_[0, 1 + np.flatnonzero(np.diff(steps))]
                for r, wave in enumerate(waves):
                    tracks[r].write(wave * gain)
                    energy[r] += np.sum(wave**2, dtype=np.float64)
                    peaks = np.maximum.reduceat(np.abs(wave).max(axis=1), changes)
                    np.maximum.at(bars[r], steps[changes], peaks * gain)
        finally:
            for f in tracks:
                f.close()
    result = {
        "version": "1.8",
        "device": backend,
        "refinement": bool(plan),
        "trebleCleanup": mode != "voice",
        "transitionCleanup": mode in ("melody", "violin"),
        "id": job_id,
        "name": name,
        "mode": mode,
        "modeName": MODES[mode],
        "options": options,
        "duration": n / SR,
        "samples": n,
        "gain": gain,
        "rate": SR,
        "probe": score,
        "removed": float(energy[2] / max(energy[0], 1e-12)),
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "elapsed": round(time.monotonic() - begin, 1),
        "bars": bars.round(4).astype(float).round(4).tolist(),
        "pitch": contour,
    }
    if neural is not None:
        result["neural"] = neural
        neural.update(renderStep=block - overlap, overlap=overlap)
    if plan:
        if fallback:
            result["deviceNote"] = fallback
        result["phrases"] = plan.phrases
        result["guidance"] = dict(
            source=ref.source if ref else kind if kind in ("mix", "file") else "auto",
            spatial=bool(plan.ref and plan.ref.spatial),
            templates=len(plan.ref.notes) if plan.ref else 0,
            timbreTracking=plan.confidence is not None,
        )
    (stage / "分析.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    check()
    out = dest / (time.strftime("%Y%m%d_%H%M%S_") + safe_title(name) + "_" + job_id)
    stage.rename(out)
    return out, result
