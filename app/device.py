"""Optional project-local CUDA backend. The CPU runner has no CUDA dependency."""

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft, ndimage

from app import dsp

ROOT = dsp.ROOT
runtime = ROOT / "runtime"
CPU = (np, ndimage, dsp.FREQ)
_handles = []


@lru_cache(1)
def gpu():
    if os.environ.get("XIANWAI_DEVICE", "auto").lower() == "cpu":
        return None, "已选择 CPU"
    try:
        for key, folder in [
            ("TEMP", "tmp"),
            ("TMP", "tmp"),
            ("TMPDIR", "tmp"),
            ("CUPY_CACHE_DIR", "cache/cupy"),
            ("CUDA_CACHE_PATH", "cache/cuda"),
        ]:
            path = runtime / folder
            path.mkdir(exist_ok=True, parents=True)
            os.environ[key] = str(path)
        for folder in ("gpu", "gpulibs"):
            directory = str(runtime / "cuda" / folder)
            if directory not in sys.path:
                sys.path.append(directory)
        if hasattr(os, "add_dll_directory") and os.environ.get("CUDA_PATH"):
            directory = Path(os.environ["CUDA_PATH"]) / "bin"
            if directory.is_dir():
                _handles.append(os.add_dll_directory(str(directory)))
        import cupy as cp
        from cupyx.scipy import ndimage as filters

        free, total = cp.cuda.runtime.memGetInfo()
        if free < 3 * 1024**3:
            return None, "可用显存不足 3 GB"
        name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        x = filters.gaussian_filter1d(cp.ones((3, 512), "f"), 1)
        if abs(float(cp.fft.rfft(x)[0, 0].real) - 512) > 0.01:
            raise RuntimeError("FFT check failed")
        return (cp, filters, cp.asarray(dsp.FREQ)), name
    except Exception as exc:
        return None, (str(exc) or type(exc).__name__).splitlines()[0][:150]


def host(x):
    return x if isinstance(x, np.ndarray) else x.get()


def release(dev):
    if dev is not CPU:
        xp = dev[0]
        xp.cuda.get_current_stream().synchronize()
        xp.fft.config.get_plan_cache().clear()
        xp.get_default_memory_pool().free_all_blocks()
        xp.get_default_pinned_memory_pool().free_all_blocks()


def transform(wave, length, hop, dev):
    xp = dev[0]
    pad = length // 2
    x = xp.pad(xp.asarray(wave).T, ((0, 0), (pad, pad)), mode="reflect")
    count = 1 + wave.shape[0] // hop
    s, t = x.strides
    frames = xp.lib.stride_tricks.as_strided(x, (x.shape[0], count, length), (s, t * hop, t))
    win = xp.asarray(np.hanning(length + 1)[:-1].astype("f"))
    return (fft if xp is np else xp.fft).rfft(frames * win)


def inverse(z, n, length, hop, dev):
    xp = dev[0]
    win = xp.asarray(np.hanning(length + 1)[:-1].astype("f"))
    frames = (fft if xp is np else xp.fft).irfft(z, n=length) * win
    size = (z.shape[1] - 1) * hop + length
    out = xp.zeros((2, size), "f")
    norm = xp.zeros(size, "f")
    for off in range(0, length, hop):
        stop = off + z.shape[1] * hop
        out[:, off:stop] += frames[:, :, off : off + hop].reshape(2, -1)
        norm[off:stop].reshape(-1, hop)[:] += win[off : off + hop] ** 2
    sel = slice(length // 2, length // 2 + n)
    return (out[:, sel] / norm[None, sel]).T.copy()


def decay(peaks, xp, rate=0.939):
    """Forward maximum with exponential decay. Each column is independent."""
    if xp is np:
        tail = np.empty_like(peaks)
        state = np.zeros(peaks.shape[1], "f")
        for t, frame in enumerate(peaks):
            state = np.maximum(frame, state * rate)
            tail[t] = state
        return tail
    kernel = xp.RawKernel(
        r"""
    extern "C" __global__ void trail(const float *p, float *out,int rows,int cols,float rate){
        int c=blockDim.x*blockIdx.x+threadIdx.x;
        if(c>=cols) return;
        float s=0;
        for(int i=c;i<rows*cols;i+=cols){
            s=fmaxf(p[i],rate*s);
            out[i]=s;
        }
    }""",
        "trail",
    )
    n, k = peaks.shape
    tail = xp.empty((n, k), "f")
    kernel(
        ((k + 127) // 128,),
        (128,),
        (xp.ascontiguousarray(peaks), tail, np.int32(n), np.int32(k), np.float32(rate)),
    )
    return tail
