#!/usr/bin/env python3
"""How fast does Li's LRA fitting law approach the criterion optimum on a frozen matrix?
Frozen X (128x384, power-law spectrum as in exp_echelon.verify), LRA rank 32 + diag, one fitting step
per iteration at preconditioner lr 1; records criterion value / Muon's value (2 sqrt(l) * sum sigma)
and the first step reaching 1.02x. Output: assets/images/echelon_fitspeed.json"""
import json, math, os
import numpy as np, torch
from exp_echelon import LRAOneSided, crit_terms

def rand_X(rng, s, l, decay=0.6):
    A = rng.standard_normal((s, l)); Uu, _, Vh = np.linalg.svd(A, full_matrices=False)
    sig = (1 + np.arange(s)) ** -decay * np.exp(0.2 * rng.standard_normal(s))
    return (Uu * np.sort(sig)[::-1]) @ Vh

out = {}
for seed in range(3):
    rng = np.random.default_rng(seed); s, l, r = 128, 384, 32
    X = rand_X(rng, s, l); muon = 2 * math.sqrt(l) * np.linalg.svd(X, compute_uv=False).sum()
    lra = LRAOneSided(s, r, torch.Generator().manual_seed(seed + 1), dtype=torch.float64)
    Xt = torch.from_numpy(X); hit = None; trace = {}
    for it in range(1, 5001):
        lra.step(Xt, 1.0)
        if it in (10, 100, 300, 1000, 2000, 5000) or (hit is None and it % 10 == 0):
            U, V, d = [z.numpy() for z in lra.UVd]
            Qf = (np.eye(s) + U @ V.T) * d.T; a, b = crit_terms(X, Qf.T @ Qf); ratio = (a + b) / muon
            if it in (10, 100, 300, 1000, 2000, 5000): trace[it] = round(float(ratio), 4)
            if hit is None and ratio <= 1.02: hit = it
    out[f"seed{seed}"] = {"steps_to_1.02x_muon": hit, "ratio_by_step": trace}
    print(seed, hit, trace)
json.dump({"setup": "frozen 128x384, rank 32 + diag LRA, Li's law, preconditioner lr 1, one fit step per iteration", "results": out},
          open(os.path.join(os.path.dirname(__file__), "../../assets/images/echelon_fitspeed.json"), "w"), indent=1)
