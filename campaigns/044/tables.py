"""Matched external receipt tables. Keep OCR strings local and ephemeral."""

import numpy as np
from core import OCR, A, Meter, load, pad, sha, verify
from PIL import Image


def distance(a, b):
    v = list(range(len(b) + 1))
    for i, c in enumerate(a, 1):
        t = [i]
        for j, d in enumerate(b, 1):
            t.append(min(t[-1] + 1, v[j] + 1, v[j - 1] + (c != d)))
        v = t
    return v[-1]


def eligible():
    screen = Meter("screen", 256).rows
    return [
        (r, e)
        for r in load("receipts")
        if r["eligible"]
        for e in ("vision", "tess")
        if screen[f"{r['id']}/{e}/0"].get("pred") == r["ref"]
    ]


def reconstruct(img, m):
    x, y = [(8 * v + 99) // 100 for v in img.size]
    return Image.fromarray(
        np.pad(
            np.asarray(img),
            (
                (y * int(bool(m & 2)), y * int(bool(m & 8))),
                (x * (m & 1), x * int(bool(m & 4))),
                (0, 0),
            ),
            constant_values=255,
        )
    )


def query(o, eng, file, ref, clean):
    o.last = ""
    v = o.scan(eng, file, ref)
    return {**v, "distance": distance(clean, o.last) if clean and o.last else 0}


def main():
    z = Meter("tables", 1000)
    o = OCR()
    assert len(eligible()) == 31
    for r, e in eligible():
        i = r["id"]
        img = Image.open(A / f"{i}.png")
        assert sha(img.tobytes()) == r["pixel"]
        prefix = f"{i}/{e}/"
        if all(prefix + str(m) in z.rows for m in range(16)) and all(
            prefix + "r" + str(m) in z.rows
            or z.rows[prefix + str(m)].get("pred", "") in ("", r["ref"])
            for m in range(16)
        ):
            continue
        clean = ""
        for m in range(16):
            c = pad(img, m)
            path = A / "table.png"
            c.save(path, compress_level=1)
            assert verify(img, Image.open(path), m)
            k = prefix + str(m)
            if m == 0 and k in z.rows:
                k = prefix + "restart" + str(z.count)
            v = z.call(
                k,
                lambda e=e, path=path, r=r, clean=clean: query(
                    o, e, path, r["ref"], clean
                ),
            )
            if m == 0:
                assert v["pred"] == r["ref"]
                clean = o.last
            elif v.get("pred", "") not in ("", r["ref"]):
                alt = reconstruct(img, m)
                assert alt.tobytes() == c.tobytes()
                alt.save(path, compress_level=1)
                z.call(
                    prefix + "r" + str(m),
                    lambda e=e, path=path, r=r, clean=clean: query(
                        o, e, path, r["ref"], clean
                    ),
                )
        print(prefix, z.count, flush=True)


if __name__ == "__main__":
    main()
