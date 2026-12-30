"""Loopback integration checks for file submission, errors, cancellation and seeking."""

import io
import json
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

import main as srv
from tests.roles import guide_wave
from tests.violin import make


def exercise():
    with TemporaryDirectory(dir=srv.TMP) as tmp, srv.Server(("127.0.0.1", 0), srv.Handler) as server:
        server.localhost = "127.0.0.1:" + str(server.server_address[1])
        url = "http://" + server.localhost + srv.TOKEN
        dest = Path(tmp) / "out"
        dest.mkdir()
        srv.OUTPUT = dest
        saved = srv.engine.process
        srv.engine.process = lambda *args: saved(*args, dest=dest)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def call(route, data=None):
            with urlopen(url + route, data, timeout=30) as res:
                return json.load(res)

        def wait_for_job():
            for _ in range(300):
                status = call("state")
                if status["state"] != "running":
                    return status
                time.sleep(0.2)
            raise TimeoutError()

        def post(mode, data):
            return call(
                "process?"
                + urlencode(
                    dict(mode=mode, start=0, seconds=0, strength=96, noise=20, name="实测 · 片段.mp3")
                ),
                data,
            )

        try:
            urlopen(Request(url + "history", headers={"Origin": "https://example.org"}))
            raise AssertionError("unexpected origin accepted")
        except HTTPError as error:
            assert error.code == 403
        wave = (srv.BASE / "app" / "duet.wav").read_bytes()
        assert post("voice", wave)["accepted"]
        call("cancel", b"")
        assert wait_for_job()["state"] == "cancelled"
        assert not list(dest.iterdir())
        print("cancel ok", flush=True)
        vocal_path = srv.RUN / "vocal_example.mp3"
        # Source archives contain only the original VSCO-based practice piece.
        audio = vocal_path.read_bytes() if vocal_path.is_file() else wave
        assert post("auto", audio)["accepted"]
        status = wait_for_job()
        assert status["state"] == "done", status
        track = call("history")[0]
        result = call("result?id=" + track["id"])
        assert result["mode"] == ("voice" if vocal_path.is_file() else "melody")
        print(result["name"], result["mode"], result["duration"], result["probe"], flush=True)
        with urlopen(
            Request(url + "wav?track=1&id=" + track["id"], headers={"Range": "bytes=0-63"})
        ) as res:
            assert res.status == 206 and res.read().startswith(b"RIFF")
        # Match the two-part Blob produced in ui.js. The reference is first.
        if (srv.RUN / "notes").is_dir():
            solo, bed = make()
        else:
            solo = sf.read(io.BytesIO(wave), dtype="float32")[0]
            bed = np.zeros_like(solo)

        def encode(x):
            f = io.BytesIO()
            sf.write(f, x, 44100, format="WAV", subtype="PCM_24")
            return f.getvalue()

        source = encode((solo + bed)[: 6 * 44100])
        ref = encode(solo[9 * 44100 : 13 * 44100])
        q = dict(
            mode="auto",
            start=0,
            seconds=6,
            strength=100,
            noise=70,
            name="合奏.wav",
            reference="file",
            refBytes=len(ref),
            refSeconds=4,
            protect="2-3.5",
        )
        for bad in [
            dict(refBytes=0),
            dict(mode="voice"),
            dict(protect="4-1"),
            dict(refStart="nan"),
            dict(neural="1", clarity=101),
            dict(neural="1", clarity=-1),
        ]:
            try:
                call("process?" + urlencode(q | bad), ref + source)
                raise AssertionError("invalid request accepted")
            except HTTPError as e:
                assert e.code == 400
        assert call("process?" + urlencode(q), ref + source)["accepted"]
        status = wait_for_job()
        assert status["state"] == "done", status
        r = call("result?id=" + status["id"])
        assert r["mode"] == "melody" and r["guidance"]["source"] == "file" and r["phrases"]
        path = srv.files[r["id"]]
        raw, back, lead = [sf.read(path / (s + ".wav"))[0] for s in srv.STEMS]
        keep = slice(2 * 44100, round(3.5 * 44100))
        assert np.array_equal(raw[keep], back[keep]) and not lead[keep].any()
        assert np.max(abs(lead)) > 0.003
        q.update(reuse=r["id"], reference="mix", refBytes=0, refStart=1, refSeconds=3)
        assert call("process?" + urlencode(q), b"")["accepted"]
        status = wait_for_job()
        assert status["state"] == "done", status
        new = call("result?id=" + status["id"])
        assert new["guidance"]["source"] == "mix" and new["samples"] == len(raw)
        assert new["name"] == r["name"] and new["id"] != r["id"]
        alt = sf.read(srv.files[new["id"]] / "主声部.wav")[0]
        assert np.max(abs(alt - lead)) > 1e-4
        guide = encode(guide_wave()[: 6 * 44100])
        q.update(reference="guide", refBytes=len(guide))
        assert call("process?" + urlencode(q), guide)["accepted"]
        status = wait_for_job()
        assert status["state"] == "done", status
        guided = call("result?id=" + status["id"])
        assert guided["guidance"]["source"] == "guide"
        assert guided["pitch"][-1][1] == 0
        print("file reference, marked interval, reuse, local reference and validation ok")
        server.shutdown()
    print("upload, automatic routing, history and seek ok")


if __name__ == "__main__":
    exercise()
