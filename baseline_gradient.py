"""Gradient-trained counterpart: the same strict block and the same encoder (t = x A, then P passes there and back with fixed matrices, folds shared
between all passes and the rebuilding), everything trained end to end with Adam. Usage: baseline_gradient.py P EPOCHS [LR] [stack]
stack: control without the way back. The encoder is the block itself, stacked P times: z <- z + relu(z A_i N' - c) V G, the same folds in every layer
(and in the rebuilding), a linear reading A_i (D x d) per layer; the position is a last linear reading of z. One plain pass per layer, so P = 8 costs as
much as 4 passes there and back. P = 0: linear reading only."""
import sys
import time

import torch

import run_mnist, fold_block as FB
dev, d, k = FB.dev, 50, 2000; P, epochs, lr = int(sys.argv[1]), int(sys.argv[2]), float((sys.argv + ["1e-3"])[3]); stack = sys.argv[-1] == "stack"; Xf, Xv, Xt, _, _ = run_mnist.load(); X, mu, C = FB.centred(FB.f64(Xf)); Xt = (FB.f64(Xt) - mu).float(); Xv = (FB.f64(Xv) - mu).float(); torch.manual_seed(0); D = X.shape[1]
lam, U = torch.linalg.eigh(C); U, sd = U[:, -d:].float(), lam[-d:].sqrt().float(); par = lambda v: torch.nn.Parameter(v.clone())
A, N, c, V, L, b, B = par(U / sd), par(torch.randn(k, d, device=dev) / 150 ** .5), par(torch.randn(k, device=dev) / 150 ** .5), par(torch.zeros(k, D, device=dev)), par((U * sd).T), par(torch.zeros(D, device=dev)), par(U)
K, M, a = [par(torch.diag(0.5 / sd ** 2)) for _ in range(P)], [par(torch.zeros(d, d, device=dev)) for _ in range(P)], [par(torch.zeros(d, device=dev)) for _ in range(P)]
if stack: K, M, a = [par(U / sd) for _ in range(P)], [par(torch.full((1,), -0.5, device=dev)) for _ in range(P)], []
def f(x):
    if stack:
        Q = torch.linalg.qr(B)[0]; S = V - (V @ Q) @ Q.T; z = x
        for i in range(P): z = z + M[i] * (torch.relu(z @ K[i] @ N.T - c) @ S)
        t = z @ A; return b + t @ L + torch.relu(t @ N.T - c) @ S
    Q = torch.linalg.qr(B)[0]; S = V - (V @ Q) @ Q.T; t = x @ A; mv = torch.zeros_like(t)                 # shifts exactly perpendicular to the normal subspace
    for i in range(P):
        s = t @ N.T - c; r = x - (b + t @ L + torch.relu(s) @ S); mv = (r @ L.T + ((r @ S.T) * (s > 0)) @ N) @ K[i] + mv @ M[i] + a[i]; t = t + mv
    return b + t @ L + torch.relu(t @ N.T - c) @ S
opt = torch.optim.Adam([A, N, c, V, L, b, B] + K + M + a, lr=lr); bs = 256; steps = epochs * (len(X) // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05); t0 = time.time()
ev = lambda X: float(sum(((x - f(x)) ** 2).sum() for x in X.split(5000)) / ((X - X.mean(0)) ** 2).sum())
for ep in range(1, epochs + 1):
    for ix in torch.randperm(len(X), device=dev)[:len(X) // bs * bs].split(bs):
        loss = ((X[ix] - f(X[ix])) ** 2).sum(1).mean(); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([A, N, c, V, L, b, B] + K + M + a, 10.0); opt.step(); sch.step()
    if ep % (epochs // 4) == 0:
        with torch.no_grad(): print(f"gradient-trained, " + (f"{P} stacked blocks" if stack else f"{P} passes") + f", epoch {ep} of {epochs}: fitting {ev(X):.4f}, held out {ev(Xv):.4f}, test {ev(Xt):.4f} [{time.time() - t0:.0f} s]", flush=True)
import os
if "SAVE" in os.environ:
    with torch.no_grad(): Q = torch.linalg.qr(B)[0]; torch.save(dict(A=A.data, N=N.data, c=c.data, V=(V - (V @ Q) @ Q.T).data, L=L.data, b=b.data, K=[k_.data for k_ in K], M=[m_.data for m_ in M], a=[a_.data for a_ in a], mu=mu), os.environ["SAVE"])
