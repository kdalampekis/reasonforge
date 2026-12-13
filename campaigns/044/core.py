"""Local 044 inputs, bounds and count-before-query ledger."""

import hashlib
import io
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from reasonforge.memory import atomic

D = Path("data/044")
A = Path("artifacts/044")
O = Path("campaigns/044/evidence")
O.mkdir(exist_ok=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(name, obj):
    atomic(O / (name + ".json"), obj)


def load(name):
    return json.loads((O / (name + ".json")).read_text())


class Meter:
    def __init__(self, name, cap):
        self.path = O / (name + ".jsonl")
        self.cap = cap
        self.rows = {}
        self.count = 0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                a = json.loads(line)
                if "begin" in a:
                    self.count += 1
                else:
                    self.rows[a["key"]] = a

    def call(self, key, fn):
        if key not in self.rows:
            if self.count >= self.cap:
                raise RuntimeError("cap")
            with self.path.open("a") as f:
                print(json.dumps({"begin": key}), file=f, flush=True)
                self.count += 1
                t = time.monotonic()
                result = fn()
                row = {"key": key, "wall": time.monotonic() - t, **result}
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                self.rows[key] = row
        return self.rows[key]


def digits(s):
    return "".join(re.findall("[0-9]", str(s)))


def clean_key(s):
    return re.sub("[^a-z]", "", s.lower())


def field(s):
    v = clean_key(s)
    return ("total" in v or v in ("due", "amountdue", "balance", "jumlah")) and not any(
        x in v
        for x in ["subtotal", "qty", "items", "item", "tax", "diskon", "discount"]
    )


def parse(lines):
    nums = []
    cand = []
    for j, s in enumerate(lines):
        matches = [digits(x) for x in re.findall(r"\d+(?:[.,]\d+)*", s)]
        nums += matches
        if field(s):
            group = matches
            for other in lines[j + 1 : j + 3]:
                if group or field(other):
                    break
                group = [digits(x) for x in re.findall(r"\d+(?:[.,]\d+)*", other)]
            if group:
                cand.append(group[-1])
    return cand[0] if cand else "", nums


def prep():
    table = pq.read_table(D / "cord0.parquet")
    out = []
    hashes = []
    for idx, r in enumerate(table.to_pylist()):
        g = json.loads(r["ground_truth"])
        assert g["meta"]["split"] == "train"
        image = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        thumb = np.asarray(image.convert("L").resize((17, 16)), int)
        h = int.from_bytes(np.packbits(thumb[:, 1:] > thumb[:, :-1]).tobytes())
        lines = g["valid_line"]

        def text(line, key):
            return " ".join(w["text"] for w in line["words"] if int(w["is_key"]) == key)

        ll = [l for l in lines if l["category"] == "total.total_price"]
        money = g["gt_parse"].get("total", {})
        total = str(money.get("total_price", "")) if isinstance(money, dict) else ""
        ref = digits(total)
        key = text(ll[0], 1) if len(ll) == 1 else ""
        reason = "ok"
        if len(ll) != 1:
            reason = "not_unique"
        elif (
            not re.fullmatch(r"(?:\d{1,3}(?:[.,]\d{3})+|\d+)", total)
            or digits(text(ll[0], 0)) != ref
        ):
            reason = "format_or_mismatch"
        elif not field(key):
            reason = "key"
        layout = "|".join(
            l["category"] + "=" + clean_key(text(l, 1)) for l in lines if text(l, 1)
        )
        group = sha(layout.encode())
        imagehash = sha(image.tobytes())
        hashes.append(h)
        alt = {
            l["category"]: sha(digits(text(l, 0)).encode())
            for l in lines
            if l["category"].startswith(("total.", "sub_total.")) and digits(text(l, 0))
        }
        canonical = [text(l, 1) + " " + text(l, 0) for l in lines]
        oracle = parse(canonical)[0]
        path = A / f"{idx}.png"
        image.save(path, compress_level=1)
        out.append(
            {
                "id": idx,
                "why": reason,
                "layout": group,
                "pixel": imagehash,
                "ref": sha(ref.encode()),
                "oracle": oracle == ref,
                "alt": alt,
                "size": image.size,
            }
        )
    # Connected components before sampling, including ineligible rows as links.
    groups = list(range(len(out)))
    for i, r in enumerate(out):
        for j in range(i):
            if (
                r["layout"] == out[j]["layout"]
                or (hashes[i] ^ hashes[j]).bit_count() <= 10
            ):
                a, b = groups[i], groups[j]
                groups = [min(a, b) if t in (a, b) else t for t in groups]
    seen = set()
    for r, t in zip(out, groups, strict=True):
        r["group"] = t
        r["eligible"] = r["why"] == "ok" and t not in seen
        if r["eligible"]:
            seen.add(t)
    write("receipts", out)
    print("eligible groups", len(seen), flush=True)


class OCR:
    def __init__(self):
        self.vision = subprocess.Popen(
            [str(A / "vision")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def scan(self, eng, file, ref):
        if eng == "vision":
            assert self.vision.stdin is not None and self.vision.stdout is not None
            self.vision.stdin.write(str(file.resolve()) + "\n")
            self.vision.stdin.flush()
            lines = json.loads(self.vision.stdout.readline())
            if lines is None:
                return {"error": "vision"}
        else:
            try:
                p = subprocess.run(
                    [
                        "tesseract",
                        str(file),
                        "stdout",
                        "-l",
                        "eng",
                        "--oem",
                        "1",
                        "--psm",
                        "6",
                    ],
                    env={**os.environ, "OMP_THREAD_LIMIT": "1"},
                    capture_output=True,
                    check=False,
                    timeout=12,
                )
            except subprocess.TimeoutExpired:
                return {"error": "timeout"}
            if p.returncode:
                return {"error": "tesseract"}
            lines = p.stdout.decode(errors="replace").splitlines()
        v, nums = parse(lines)
        self.last = v
        return {
            "pred": sha(v.encode()) if v else "",
            "present": any(sha(n.encode()) == ref for n in nums),
            "tokens": len(nums),
            "text_hash": sha(json.dumps(lines).encode()),
        }


def pad(img, m):
    w, h = img.size
    dx, dy = math.ceil(0.08 * w), math.ceil(0.08 * h)
    l, t, r, b = [s if m & (1 << k) else 0 for k, s in enumerate((dx, dy, dx, dy))]
    copy = Image.new("RGB", (w + l + r, h + t + b), "white")
    copy.paste(img, (l, t))
    return copy


def verify(img, c, m):
    w, h = img.size
    dx, dy = (8 * w + 99) // 100, (8 * h + 99) // 100
    l, t = dx * int(bool(m & 1)), dy * int(bool(m & 2))
    a = np.array(c)
    if c.size != (w + l + dx * bool(m & 4), h + t + dy * bool(m & 8)):
        return False
    if not np.array_equal(a[t : t + h, l : l + w], np.asarray(img)):
        return False
    a[t : t + h, l : l + w] = 255
    return bool((a == 255).all())


def run():
    prep()
    o = OCR()
    z = Meter("screen", 256)
    reps = [r for r in load("receipts") if r["eligible"]][:96]
    for repeat, rs in enumerate((reps, reps[:16])):
        for r in rs:
            i = r["id"]
            file = A / f"{i}.png"
            img = Image.open(file)
            assert sha(img.tobytes()) == r["pixel"]
            c = pad(img, 15)
            assert verify(img, c, 15)
            c.putpixel((0, 0), (0, 0, 0))
            assert not verify(img, c, 15)
            for eng in ("vision", "tess"):
                z.call(
                    f"{i}/{eng}/{repeat}",
                    lambda eng=eng, file=file, r=r: o.scan(eng, file, r["ref"]),
                )
    print(z.count, flush=True)


if __name__ == "__main__":
    run()
