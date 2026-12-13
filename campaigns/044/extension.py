"""Wave IV. Evaluate frozen OCR, never infer semantic preservation on lossy probes."""

import numpy as np
from core import OCR, A, Meter, load, sha
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from tables import eligible


def render(img, m, i):
    if m < 16:
        w, h = img.size
        dx, dy = [max(40, ((8 if m & 4 == 0 else 16) * k + 99) // 100) for k in (w, h)]
        x, y = (dx if m & 1 else 0), (dy if m & 2 else 0)
        c = Image.new("RGB", (w + dx, h + dy), "white")
        c.paste(img, (x, y))
        if m & 8:
            ImageDraw.Draw(c).text(
                (4, 4 if y else h + 4),
                "COPY",
                fill="black",
                font=ImageFont.load_default(size=20),
            )
        return c
    if m == 16:
        return img.filter(ImageFilter.GaussianBlur(radius=1))
    if m == 17:
        return ImageEnhance.Contrast(img).enhance(0.65)
    if m == 18:
        return img.transform(
            img.size,
            Image.Transform.AFFINE,
            (1, 0.01 * img.width / img.height, 0, 0, 1, 0),
            resample=Image.Resampling.BILINEAR,
            fillcolor="white",
        )
    if m != 19:
        raise ValueError(m)
    a = np.asarray(img)
    noise = np.random.default_rng([44, i]).normal(0, 4, a.shape)
    return Image.fromarray(np.rint(np.clip(a + noise, 0, 255)).astype("uint8"))


def certify(img, c, m):
    if m >= 16:
        return "UNKNOWN"
    dw, dh = c.width - img.width, c.height - img.height
    x = dw * (m % 2)
    y = dh * ((m // 2) % 2)
    a = np.array(c)
    region = a[y : y + img.height, x : x + img.width]
    assert np.array_equal(region, np.asarray(img))
    region[:] = 255
    if m < 8:
        assert (a == 255).all()
        return "transport"
    assert (a != 255).any()
    return "synthetic"


def main():
    assert len(load("formal")) == 31
    z = Meter("extension", 2000)
    o = OCR()
    path = A / "extension.png"
    for r, e in eligible():
        i = r["id"]
        img = Image.open(A / f"{i}.png")
        assert sha(img.tobytes()) == r["pixel"]
        for m in range(-1, 20):
            prefix = f"{i}/{e}/{m}"
            c = img if m < 0 else render(img, m, i)
            c.save(path, compress_level=1)
            check = Image.open(path)
            status = "clean" if m < 0 else certify(img, check, m)
            h = sha(str(c.size).encode() + check.tobytes())

            def scan(e=e, r=r, h=h, status=status):
                return {**o.scan(e, path, r["ref"]), "status": status, "input": h}

            a = z.call(prefix, scan)
            assert a["input"] == h
            if m == -1:
                assert a["pred"] == r["ref"]
            elif a.get("pred", "") not in ("", r["ref"]):
                z.call(prefix + "/r", scan)
        print(i, e, z.count, flush=True)


if __name__ == "__main__":
    main()
