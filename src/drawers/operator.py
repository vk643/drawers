"""Four-table fixed-comparison Drawers and an exact learned product-key control."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def normalized(projected):
    return projected / (projected.abs().mean(-1, keepdim=True) + 1e-6)


def binary_addresses(z, anchor_a, anchor_b, powers, tau):
    """Normalized z [B,H,T,D] to 16 cell IDs and weights, grouped by table."""
    a = anchor_a[None, :, None].expand(*z.shape[:-1], -1)
    b = anchor_b[None, :, None].expand_as(a)
    margins = (z.gather(-1, a) - z.gather(-1, b)).unflatten(-1, (4, len(powers)))
    home = ((margins > 0) * powers).sum(-1)
    neg_cost, bit = (-margins.abs()).topk(2)
    flip_a, flip_b = powers[bit].unbind(-1)
    cost_a, cost_b = (-neg_cost).unbind(-1)
    flips = torch.stack((torch.zeros_like(flip_a), flip_a, flip_b, flip_a ^ flip_b), -1)
    offsets = torch.arange(4, device=z.device)[:, None] * (1 << len(powers))
    ids = ((home[..., None] ^ flips) + offsets).flatten(-2)
    cost = torch.stack((torch.zeros_like(cost_a), cost_a, cost_b, cost_a + cost_b), -1)
    weights = (-cost / tau).exp()
    weights = (weights / weights.sum(-1, keepdim=True)).flatten(-2)
    return ids, weights / weights.norm(dim=-1, keepdim=True)


def factor_scores(z, keys):
    left, right = z.chunk(2, dim=-1)
    return (torch.einsum("bhtd,hnd->bhtn", left, keys[0]),
            torch.einsum("bhtd,hnd->bhtn", right, keys[1]))


def product_addresses(left, right, tau, *, reduced=False):
    """Exact top 16 of additive product scores, up to tie choice."""
    n = left.shape[-1]
    if reduced:
        lv, li = left.topk(16)
        rv, ri = right.topk(16)
        scores, indices = (lv[..., :, None] + rv[..., None, :]).flatten(-2).topk(16)
        indices = li.gather(-1, indices // 16) * n + ri.gather(-1, indices % 16)
    else:
        scores, indices = (left[..., :, None] + right[..., None, :]).flatten(-2).topk(16)
    w = (scores / tau).softmax(-1)
    return indices, w / w.norm(dim=-1, keepdim=True)


def block_triangular_solve(lower, rhs):
    """Unit-diagonal lower solve using matmuls, including on MPS."""
    length = lower.shape[-1]
    width = max(16, 1 << (length - 1).bit_length())
    lower = F.pad(lower, (0, width - length, 0, width - length))
    rhs = F.pad(rhs, (0, 0, 0, width - length))
    block = 16
    diagonal = torch.stack([lower[..., i:i + block, i:i + block]
                            for i in range(0, width, block)], -3)
    power = -diagonal
    inverse = torch.eye(block, device=lower.device, dtype=lower.dtype) + power
    for _ in range(3):
        power = power @ power
        inverse = inverse + inverse @ power
    while block < width:
        left, right = inverse[..., ::2, :, :], inverse[..., 1::2, :, :]
        cross = torch.stack([lower[..., i + block:i + 2 * block, i:i + block]
                             for i in range(0, width, 2 * block)], -3)
        upper = torch.cat((left, torch.zeros_like(left)), -1)
        bottom = torch.cat((-(right @ cross @ left), right), -1)
        inverse = torch.cat((upper, bottom), -2)
        block *= 2
    return (inverse.squeeze(-3) @ rhs)[..., :length, :]


def chunk_delta(ids, weights, values, beta, cells, chunk=128):
    """Parallel evaluation of the same sequential update; returns reads and final state."""
    keys = weights.new_zeros(*weights.shape[:-1], cells).scatter_add(-1, ids, weights)
    state = values.new_zeros(*values.shape[:2], cells, values.shape[-1])
    reads = []
    for key, value, rate in zip(keys.split(chunk, 2), values.split(chunk, 2), beta.split(chunk, 2)):
        overlap = key @ key.transpose(-1, -2)
        before = key @ state
        lower = (rate[..., None] * overlap).tril(-1)
        rhs = rate[..., None] * (value - before)
        if rhs.device.type == "mps":
            delta = block_triangular_solve(lower, rhs)
        else:
            eye = torch.eye(lower.shape[-1], device=lower.device, dtype=lower.dtype)
            delta = torch.linalg.solve_triangular(eye + lower, rhs, upper=False, unitriangular=True)
        reads.append(before + overlap.tril() @ delta)
        state = state + key.transpose(-1, -2) @ delta
    return torch.cat(reads, 2), state


def step_delta(state, ids, weights, value, beta):
    """One sparse in-place inference step for state [B,H,N,D]."""
    index = ids[..., None].expand(*ids.shape, state.shape[-1])
    key = weights[..., None]
    old = state.gather(2, index)
    before = (key * old).sum(-2)
    new = old + key * (beta[..., None] * (value - before)).unsqueeze(-2)
    state.scatter_(2, index, new)
    return (key * new).sum(-2)


class Memory(nn.Module):
    def __init__(self, cells=256, route="drawers", width=128, heads=4, anchor_seed=1000):
        super().__init__()
        if route not in ("drawers", "pk") or cells < 256 or cells & (cells - 1):
            raise ValueError("use a power-of-two capacity >=256 and route drawers or pk")
        if width % heads or (width // heads) % 2:
            raise ValueError("use even per-head width")
        self.cells, self.route, self.heads, self.width = cells, route, heads, width
        self.head_width = width // heads
        self.gate = nn.Linear(width, width)
        self.norm = nn.RMSNorm(self.head_width)
        self.qk = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        gen = torch.Generator().manual_seed(anchor_seed)
        bits = (cells // 4).bit_length() - 1
        pairs = torch.combinations(torch.arange(self.head_width), 2)
        if len(pairs) < bits:
            raise ValueError("not enough reference comparisons for this width/capacity")
        choices = torch.stack([torch.randperm(len(pairs), generator=gen)[:bits]
                               for _ in range(heads * 4)])
        anchors = pairs[choices].reshape(heads, -1, 2)
        self.register_buffer("anc_a", anchors[..., 0].contiguous())
        self.register_buffer("anc_b", anchors[..., 1].contiguous())
        self.register_buffer("pow2", 2 ** torch.arange(bits - 1, -1, -1))
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.beta = nn.Linear(width, heads)
        if route == "pk":
            n = math.isqrt(cells)
            if n * n != cells:
                raise ValueError("PK requires square capacity")
            gen = torch.Generator().manual_seed(7907 + anchor_seed)
            size = self.head_width // 2
            self.pk_keys = nn.Parameter(torch.randn(2, heads, n, size, generator=gen) / math.sqrt(size))

    def heads_first(self, tensor):
        return tensor.unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)

    def addresses(self, x, *, reduced=False):
        z = normalized(self.heads_first(self.qk(x)))
        tau = self.log_tau.exp()
        if self.route == "pk":
            return product_addresses(*factor_scores(z, self.pk_keys), tau, reduced=reduced)
        return binary_addresses(z, self.anc_a, self.anc_b, self.pow2, tau)

    def readout(self, reads, x):
        out = self.norm(reads) * self.heads_first(self.gate(x).sigmoid())
        return out.transpose(1, 2).flatten(-2)

    def forward(self, x):
        ids, weights = self.addresses(x)
        reads, _ = chunk_delta(ids, weights, self.heads_first(self.v(x)),
                               self.beta(x).sigmoid().transpose(1, 2), self.cells)
        return self.readout(reads, x)

    def step(self, x, state):
        ids, weights = self.addresses(x, reduced=True)
        values = self.heads_first(self.v(x))
        beta = self.beta(x).sigmoid()
        reads = step_delta(state, ids.squeeze(2), weights.squeeze(2),
                           values.squeeze(2), beta.squeeze(1))
        return self.readout(reads.unsqueeze(2), x)


class Block(nn.Module):
    def __init__(self, cells, route, width, heads, anchor_seed):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        self.shift = nn.Linear(2 * width, width, bias=False)
        self.mixer = Memory(cells, route, width, heads, anchor_seed)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.mixer(self.shift(torch.cat((h, F.pad(h[:, :-1], (0, 0, 1, 0))), -1)))
        return x + self.mlp(self.ln2(x))


class Model(nn.Module):
    def __init__(self, cells=256, route="drawers", seed=0, width=128, heads=4, vocab=4353):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(cells, route, width, heads, 1000 * (seed + 1) + i)
                                    for i in range(2))
        self.ln = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def hidden(self, tokens):
        x = self.emb(tokens)
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, tokens):
        return self.head(self.ln(self.hidden(tokens)))

    def initial_state(self, batch):
        w = self.emb.weight
        return [(w.new_zeros(batch, b.mixer.heads, b.mixer.cells, b.mixer.head_width),
                 w.new_zeros(batch, 1, b.mixer.width)) for b in self.blocks]

    @torch.no_grad()
    def step(self, tokens, state):
        """Full incremental MQAR decoder. State contains memory and one shift cache per layer."""
        x = self.emb(tokens[:, None])
        for block, (memory, previous) in zip(self.blocks, state):
            h = block.ln1(x)
            x = x + block.mixer.step(block.shift(torch.cat((h, previous), -1)), memory)
            previous.copy_(h)
            x = x + block.mlp(block.ln2(x))
        return self.head(self.ln(x)).squeeze(1)
