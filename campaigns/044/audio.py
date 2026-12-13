"""Two fixed reference matchers. Clean-label agreement only."""

import io
import wave

import numpy as np
import pyarrow.parquet as pq
from core import D, Meter, sha, write
from scipy.fft import dct
from scipy.spatial.distance import cdist

WORDS = ["eight", "left", "two", "right"]


def signal(buf):
    with wave.open(io.BytesIO(buf)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(float) / 32768


def features(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::320]
    power = np.abs(np.fft.rfft(frames * np.hanning(400), 512))[:, :256] ** 2
    f = np.log(1e-7 + power.reshape(len(frames), 32, 8).mean(2))
    keep = power.sum(1) > 0.01 * power.sum(1).max()
    a = f[keep]
    if len(a) < 2:
        a = f
    z = a - a.mean()
    fixed = z[np.linspace(0, len(z) - 1, 20).astype(int)].flatten()
    coef = dct(a, norm="ortho", axis=1)[:, 1:14]
    return fixed / np.linalg.norm(fixed), coef


def dtw(x, y):
    d = cdist(x, y)
    p = np.full((len(x) + 1, len(y) + 1), np.inf)
    p[0, 0] = 0
    for i, j in np.ndindex(d.shape):
        p[i + 1, j + 1] = d[i, j] + min(p[i, j], p[i, j + 1], p[i + 1, j])
    return p[-1, -1] / (len(x) + len(y))


def main():
    used = set()
    clips = set()
    thumbs: set[int] = set()
    chosen = []
    counts = []
    for j, word in enumerate(WORDS):
        rows = pq.read_table(D / f"audio{j * 10}.parquet").to_pylist()
        keep = []
        for i, r in enumerate(rows):
            if r["label"] != word:
                continue
            speaker = r["speaker_id"]
            if not speaker or speaker in used:
                continue
            x = signal(r["audio"]["bytes"])
            if len(x) < 8000 or np.std(x) < 1e-5:
                continue
            k = sha(x.tobytes())
            thumb = np.packbits(features(x)[0] > 0)
            short = int.from_bytes(thumb.tobytes())
            if k in clips or any((v ^ short).bit_count() <= 16 for v in thumbs):
                continue
            clips.add(k)
            thumbs.add(short)
            used.add(speaker)
            keep.append((j, i, x))
            if len(keep) == 21:
                break
        assert len(keep) == 21
        counts.append([len(rows), sum(r["label"] == word for r in rows)])
        chosen.append(keep)
    refs = [(j, features(x)) for group in chosen for j, _, x in group[:5]]
    write(
        "speech_inputs",
        {
            "counts": counts,
            "rows": [[i for _, i, _ in g] for g in chosen],
            "words": WORDS,
            "speakers": len(used),
            "distinct_pcm": len(clips),
            "distinct_fingerprints": len(thumbs),
        },
    )
    meter = Meter("speech", 256)
    for group in chosen:
        for j, i, x in group[5:]:
            noise = np.random.default_rng([44, j, i]).normal(size=len(x))
            noise *= np.linalg.norm(x) / np.linalg.norm(noise) * 10 ** (-15 / 20)
            for n, a in enumerate((x, x + noise)):
                b = np.clip(np.rint(a * 32768), -32768, 32767).astype("<i2")
                y = signal_bytes = b.astype(float) / 32768
                if not n:
                    assert np.array_equal(x, signal_bytes)
                snr = (
                    float(20 * np.log10(np.linalg.norm(x) / np.linalg.norm(y - x)))
                    if n
                    else None
                )
                for mode in ("fixed", "dtw"):

                    def measure(y=y, mode=mode, snr=snr, b=b):
                        z = features(y)
                        dist = [
                            dtw(z[1], v[1]) if mode == "dtw" else 1 - z[0] @ v[0]
                            for _, v in refs
                        ]
                        return {
                            "pred": int(refs[np.argmin(dist)][0]),
                            "snr": snr,
                            "pcm": sha(b.tobytes()),
                        }

                    meter.call(f"{j}/{i}/{n}/{mode}", measure)
    print(meter.count)


if __name__ == "__main__":
    main()
