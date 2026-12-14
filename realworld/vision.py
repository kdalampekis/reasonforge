import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from realworld.data import TASKS, R, sha

device = "mps" if torch.backends.mps.is_available() else "cpu"


class Block(nn.Module):
    def __init__(self, a, b, s=1):
        super().__init__()
        self.conv1 = nn.Conv2d(a, b, 3, s, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(b)
        self.conv2 = nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(b)
        self.downsample = (
            nn.Sequential(nn.Conv2d(a, b, 1, s, bias=False), nn.BatchNorm2d(b))
            if s != 1
            else nn.Identity()
        )

    def forward(self, x):
        return F.relu(
            self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.downsample(x)
        )


def resnet():
    p = R / "resnet.pth"
    assert (
        sha(p.read_bytes())
        == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    )
    from collections import OrderedDict

    m = nn.Sequential(
        OrderedDict(
            conv1=nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            bn1=nn.BatchNorm2d(64),
            relu=nn.ReLU(),
            maxpool=nn.MaxPool2d(3, 2, 1),
            layer1=nn.Sequential(Block(64, 64), Block(64, 64)),
            layer2=nn.Sequential(Block(64, 128, 2), Block(128, 128)),
            layer3=nn.Sequential(Block(128, 256, 2), Block(256, 256)),
            layer4=nn.Sequential(Block(256, 512, 2), Block(512, 512)),
            avgpool=nn.AdaptiveAvgPool2d(1),
            flat=nn.Flatten(),
            fc=nn.Linear(512, 1000),
        )
    )
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    return m[:-1].eval().to(device)


def compact():
    layers = []
    a = 3
    for b in [32, 64, 128]:
        layers.extend(
            [
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
        a = b
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 2)
    )


def prep(x, size):
    z = F.interpolate(
        x.permute(0, 3, 1, 2).to(device).float() / 255,
        (size, size),
        mode="bilinear",
        align_corners=False,
    )
    return (
        z - z.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / z.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


def train(task):
    torch.manual_seed(18077)
    m = compact().to(device)
    data = np.load(R / f"{task}-dev/train.npz")
    x = prep(torch.tensor(data["x"]), 48)
    y = torch.tensor(data["y"], device=device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24)
    for epoch in range(24):
        for ix in torch.randperm(len(y)).split(128):
            v = x[ix]
            if torch.rand(1).item() < 0.5:
                v = v.flip(3)
            opt.zero_grad()
            loss = F.cross_entropy(m(v), y[ix])
            loss.backward()
            opt.step()
        schedule.step()
    torch.save(m.cpu().state_dict(), R / f"{task}-compact.pt")
    return m[:-1].eval().to(device)


def variants(x, m, env):
    # Bit 0 and 1 toggle left/right. Pet bit 2 removes foreground for diagnostics only.
    n = len(x)
    pet = len(m) > 0
    if pet:
        a = x.copy()
        bg = m == 2
    else:
        a = np.pad(x, ((0, 0), (3, 3), (3, 3), (0, 0)), constant_values=122)
        bg = np.ones(a.shape[:3], bool)
        bg[:, 3:-3, 3:-3] = False
    h = a.shape[1]
    yy, xx = np.indices((h, h))
    out = []
    for j in range(8 if pet else 4):
        z = a.copy()
        for k in [0, 1]:
            if j >> k & 1:
                mask = bg & ((xx >= h // 2) == k)
                stripe = ((xx // (4 + env) + yy // (7 - env)) % 2) * 35
                tile = (
                    np.array([[32, 90, 180], [190, 110, 25]])[env] + stripe[:, :, None]
                ).astype(np.uint8)
                z[mask] = np.broadcast_to(tile, z.shape)[mask]
        if j >= 4:
            z[m == 1] = 127
        if pet and j < 4:
            assert np.array_equal(z[m != 2], x[m != 2])
        if not pet:
            assert np.array_equal(z[:, 3:-3, 3:-3], x)
        out.append(z)
    return np.stack(out, 1).reshape(n, -1, h, h, 3)


@torch.no_grad()
def embed(m, x, size):
    return torch.cat(
        [m(prep(z, size)).cpu() for z in torch.from_numpy(x).split(96)]
    ).numpy()


def cache(task, split, arch, m):
    d = R / f"{task}-{'test' if split == 'test' else 'dev'}"
    with np.load(d / (split + ".npz")) as data:
        x = data["x"]
        panel = data["panel"]
        size = 48 if arch == "compact" else 128
        base = embed(m, x, size)
        features = []
        for env in [0, 1]:
            v = variants(x[panel], data["mask"], env)
            f = embed(m, v.reshape(-1, *v.shape[2:]), size).reshape(
                len(v), v.shape[1], -1
            )
            features.append(f)
        z = np.stack(features, 1)
        assert np.isfinite(z).all() and np.isfinite(base).all()
        np.savez(d / f"{split}-{arch}.npz", base=base, z=z)


def run(final=False):
    strong = resnet()
    for task in TASKS:
        for arch in ["resnet", "compact"] if task in TASKS[:2] else ["resnet"]:
            start = time.monotonic()
            m = strong
            if arch == "compact":
                if final:
                    model = compact()
                    model.load_state_dict(
                        torch.load(R / f"{task}-compact.pt", weights_only=True)
                    )
                    m = model[:-1].eval().to(device)
                else:
                    m = train(task)
            for split in ["test"] if final else ["train", "val"]:
                cache(task, split, arch, m)
            print(task, arch, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    run()
