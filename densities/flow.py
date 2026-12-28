"""Small unconditional flow. Only sees codes, with no view or class labels."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class Velocity(nn.Module):
    def __init__(self, width=768, depth=5):
        super().__init__()
        self.register_buffer("freq", torch.linspace(1, 32, 32))
        self.init = nn.Linear(256, width)
        self.time = nn.Sequential(
            nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.body = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            for _ in range(depth)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))

    def forward(self, x, t):
        a = t * self.freq
        emb = self.time(torch.cat([a.sin(), a.cos()], 1))
        h = self.init(x) + emb
        for layer in self.body:
            h = h + layer(h + emb)
        return self.out(h).float()


def learn(z, updates):
    torch.manual_seed(7127)
    sig, mu = torch.std_mean(z, 0)
    sig = sig.clamp_min(1e-4)
    data = (z - mu) / sig
    f = Velocity().cuda()
    avg = copy.deepcopy(f).requires_grad_(False)
    lr = torch.tensor(0.0001, device="cuda")
    opt = torch.optim.AdamW(
        f.parameters(),
        lr=lr,
        weight_decay=0.01,
        betas=(0.9, 0.99),
        capturable=True,
        fused=True,
    )

    def step():
        opt.zero_grad(set_to_none=True)
        a = data[torch.randint(len(z), (512,), device="cuda")]
        noise = torch.randn_like(a)
        t = torch.rand(512, 1, device="cuda")
        x = t * a + (1 - t) * noise
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = f(x, t)
        loss = F.mse_loss(v, a - noise)
        loss.backward()
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()), list(f.parameters()), 0.01)
        return loss

    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(5):
            step()
    torch.cuda.current_stream().wait_stream(st)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step()
    for i in range(updates):
        lr.fill_(
            0.001
            * min(1.0, 0.1 + i / 300)
            * (0.1 + 0.9 * math.cos(0.5 * math.pi * i / updates) ** 2)
        )
        graph.replay()
    print("flow loss", float(loss.detach()), flush=True)
    return avg, mu, sig


@torch.no_grad()
def draw(f, mu, sig, count, seed, steps=40):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(count, 256, generator=gen, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(steps):
            t = x.new_full((1, 1), i / steps)
            v = f(x, t)
            x = x + f(x + 0.5 * v / steps, t + 0.5 / steps) / steps
    return x * sig + mu
