import copy

import torch
from torch import nn
from torch.nn import functional as F


class PairCircuit(nn.Module):
    """Normalized joint class/product distribution evaluated in log space."""

    def __init__(self, n: int):
        super().__init__()
        self.n = n
        self.prior = nn.Parameter(torch.zeros(2))
        self.pairs = nn.Parameter(torch.zeros(2, n // 2, 4))
        self.single = nn.Parameter(torch.zeros(2, 2)) if n % 2 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.n or not torch.all((x == 0) | (x == 1)):
            raise ValueError("binary input")
        code = x[:, : self.n // 2 * 2].long().reshape(len(x), -1, 2)
        index = code[:, :, 0] + 2 * code[:, :, 1]
        terms = self.pairs.log_softmax(-1)[:, torch.arange(self.n // 2), index]
        z = self.prior.log_softmax(0) + terms.sum(-1).T
        if self.single is not None:
            z = z + self.single.log_softmax(-1)[:, x[:, -1].long()].T
        return z


def train_probabilistic_circuit(net: PairCircuit, x, y, ids, seed, steps=100) -> list:
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    curve = []
    idx = torch.as_tensor(ids)
    for _ in range(steps):
        batch = idx[torch.randint(len(idx), (128,), generator=gen)]
        loss = F.cross_entropy(net(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(loss.item())
    return curve


def repair_probabilistic_circuit(
    parent: PairCircuit, x, y, ids, examples, seed
) -> tuple:
    net = copy.deepcopy(parent)
    train = torch.as_tensor(ids)
    batch = torch.cat(
        [
            train,
            torch.as_tensor(examples, dtype=torch.long).repeat(
                max(1, len(train) // 12)
            ),
        ]
    )
    curve = train_probabilistic_circuit(net, x, y, batch, seed, 40)
    return net, curve
