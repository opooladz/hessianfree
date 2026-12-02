#!/usr/bin/env python3
"""Stochastic least-squares benchmark for the post "Orthogonal Slowest Descent Is
Point-Mass Whitening" (a reply to kexue.fm/archives/11917).

Problem.  Matrix linear regression with Kronecker curvature.  W ∈ R^{32×16};
per sample, x = B^{1/2} ξ with ξ ~ N(0, I_16), output noise ε ~ N(0, σ_y² I_32),
loss ½‖L (W − W*) x + ε‖² with A = LᵀL.  A and B are symmetric positive definite
with condition number κ (λmax = 1, log-spaced spectra, random eigenbases).  The
population excess risk is the Kronecker quadratic ½ tr((W−W*)ᵀ A (W−W*) B); the
stochastic gradient of a minibatch of b = 8 samples has Fisher-like noise
(covariance proportional to the curvature) plus sampling noise, and the
minibatch Hessian-vector products that Li's Newton-type fitter consumes are
noisy (rank-b in the input factor).  The reported loss is the population excess
risk.

Methods (same minibatch stream per seed):
  sgd            heavy-ball momentum μ (swept)
  adam           (β1, 0.999), ε = 1e-8, β1 swept
  muon           Nesterov momentum μ ∈ {0.8, 0.9, 0.95, 0.99} (swept), exact polar factor (SVD)
  newton         A⁻¹ G B⁻¹ with the true curvature (oracle reference)
  rot_newton     Su's orthogonal slowest descent applied to (A⁻¹, B⁻¹): the
                 factors are rotated per step into the current gradient's
                 singular bases by the alternating von Neumann conditions
  psgd_whiten    Li's KronWhiten (psgd.py): dense ⊗ dense, momentum μ (swept),
                 whitening the gradient, chart Q0.5EQ1.5
  psgd_whiten_m  the same, whitening the momentum (pilot only; worse in both settings)
  psgd_newton    Li's KronNewton (psgd.py): dense ⊗ dense, exact minibatch
                 Hessian-vector products, momentum 0.9

Protocol.  Two curvature settings (κ = 10, 100), 5 seeds, two budgets (800 and
4000 steps) and two schedules (constant rate, and cosine decay to zero from a
peak rate; no warm-up), each budget/schedule cell tuned independently.  Rates
are chosen per method and setting by the best mean (over seeds) of the excess
risk averaged over the last 100 steps (the LoRA post's protocol).  Grids
(GRIDS below): half-octave (×√2) log grids for SGD, Muon, Adam and KronWhiten,
octave (×2) grids for the two Newton-type methods; the momentum of SGD, Muon,
KronWhiten (and Adam's β1) is swept jointly with the rate from {0.8, 0.9, 0.95, 0.99}
(KronNewton keeps 0.9; the oracle and rotated Newton use none).  Every selected rate
(and momentum) is forced interior: when a selection falls on a grid edge
the grid is extended by one step in that direction and the method rerun until
it does not.  At 4000 steps Su's rotated Newton (~30 alternating sweeps per
step) starts from its 800-step rate (same schedule) times {1/8, 1/4, 1/2, 1, 2}
and is extended by the same rule; every other method gets its full grid.

Outputs: assets/images/slowest_descent_bench{_long}{_cosine}.json and .png
(_long = 4000 steps).  The JSON records every grid point's score, the seeds,
the schedule and the selected rate and momentum.

Run:  python3.13 exp_slowest_descent_bench.py --steps 800  --schedule const
      python3.13 exp_slowest_descent_bench.py --steps 4000 --schedule const
      python3.13 exp_slowest_descent_bench.py --steps 800  --schedule cosine
      python3.13 exp_slowest_descent_bench.py --steps 4000 --schedule cosine
      (--workers N runs N single-threaded processes; --quick for a smoke test;
       --only=adam --update reruns one method and replaces it in the existing JSON;
       --table prints the post's tables with paired ratios)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
torch.set_default_dtype(torch.float64)
import psgd as li  # noqa: E402
from verify_slowest_descent_identities import slowest_descent_update  # noqa: E402

ASSETS = os.path.join(HERE, "..", "..", "assets", "images")
C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM, C_HYB = "#7a3535", "#4c5159", "#9299a3", "#b8a06a", "#a05656"

N, M, BATCH = 32, 16, 8
SIGMA_Y = 0.3
PLR = float(os.environ.get("SD_PLR", "0.3"))      # Li's preconditioner learning rate (both PSGD fitters); 0.3 chosen on a
                                                   # 300-step two-seed pilot from {0.01, 0.03, 0.1, 0.3, 0.6, 1.0} (0.1 is psgd.py's default;
                                                   # 0.6 ties, 1.0 is worse)
STEPS = 800
WINDOW = 100
SEEDS = [0, 1, 2, 3, 4]
SETTINGS = {"kappa10": 10.0, "kappa100": 100.0}
HALF = 2.0 ** 0.5
def _grid(lo: float, hi: float, ratio: float) -> np.ndarray:
    k = int(round(np.log(hi / lo) / np.log(ratio)))
    return lo * ratio ** np.arange(k + 1)


# starting grids; edge selections are extended automatically (see extend_until_interior)
GRIDS = {
    "sgd": _grid(1e-3, 1.0, HALF),
    "adam": _grid(1e-3, 0.5, HALF),
    "muon": _grid(1e-3, 0.25, HALF),
    "newton": _grid(1e-3, 2.048, 2.0),
    "rot_newton": np.logspace(-2, 0.5, 9),
    "psgd_whiten": _grid(5e-4, 0.25, HALF),
    "psgd_newton": _grid(1e-3, 2.048, 2.0),
}
RATIO = {"sgd": HALF, "adam": HALF, "muon": HALF, "newton": 2.0, "rot_newton": 10 ** (2.5 / 8), "psgd_whiten": HALF,
         "psgd_newton": 2.0, "psgd_whiten_m": HALF}
MUON_MOMENTA = [0.8, 0.9, 0.95, 0.99]
# equal tuning effort: every method with a momentum parameter has it swept jointly with its rate, from the
# same starting grid, extended like the rate (Adam's β1 plays the role of the momentum)
MOMENTUM_SWEPT = ("sgd", "adam", "muon", "psgd_whiten", "psgd_whiten_m")
# whitening the momentum instead of the gradient (Li's noisy-gradient option) was
# run on the pilot and was worse in both settings; pass --with-momentum-whitening to include it
GRIDS_EXTRA = {"psgd_whiten_m": _grid(5e-4, 0.25, HALF)}
LABELS = {
    "sgd": "SGD + momentum", "adam": "Adam", "muon": "Muon (exact polar)", "newton": "Newton A⁻¹GB⁻¹ (oracle)",
    "rot_newton": "rotated Newton (Su)", "psgd_whiten": "PSGD KronWhiten, gradient (Li)",
    "psgd_whiten_m": "PSGD KronWhiten, momentum (Li)", "psgd_newton": "PSGD KronNewton (Li)",
}
COLORS = {"sgd": C_ADAM, "adam": "#c9a86a", "muon": C_RMNP, "newton": "#3a1a1a", "rot_newton": C_MUON,
          "psgd_whiten": C_HYB, "psgd_whiten_m": "#c0736f", "psgd_newton": C_PSGD}


def spd(rng: np.random.Generator, n: int, kappa: float) -> np.ndarray:
    lam = np.logspace(-np.log10(kappa), 0, n)
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    q = q * np.sign(np.diag(r))
    return (q * lam) @ q.T


def sym_sqrt(a: np.ndarray) -> np.ndarray:
    w, q = np.linalg.eigh(a)
    return (q * np.sqrt(w)) @ q.T


def make_problem(seed: int, kappa: float):
    rng = np.random.default_rng(1000 + seed)
    A, B = spd(rng, N, kappa), spd(rng, M, kappa)
    Wstar = rng.standard_normal((N, M))
    W0 = Wstar + rng.standard_normal((N, M))
    return A, B, Wstar, W0


def run(method: str, lr: float, seed: int, kappa: float, steps: int = STEPS, schedule: str = "const",
        mu: float = 0.9) -> np.ndarray:
    torch.set_num_threads(1)
    A_np, B_np, Wstar_np, W0_np = make_problem(seed, kappa)
    A, B, Wstar = torch.tensor(A_np), torch.tensor(B_np), torch.tensor(Wstar_np)
    L, Bh = torch.tensor(sym_sqrt(A_np)), torch.tensor(sym_sqrt(B_np))
    Ainv, Binv = torch.linalg.inv(A), torch.linalg.inv(B)
    torch.manual_seed(12345 + seed)                  # psgd.py draws probe vectors from the global RNG
    W = torch.tensor(W0_np, requires_grad=True)
    gen = torch.Generator().manual_seed(7 + 100 * seed)
    X = torch.zeros(M, BATCH)
    Eps = torch.zeros(N, BATCH)

    def closure():
        R = L @ ((W - Wstar) @ X) + Eps
        return 0.5 * torch.sum(R * R) / BATCH

    def excess():
        with torch.no_grad():
            E = W - Wstar
            return 0.5 * float(torch.trace(E.T @ A @ E @ B))

    state = {}
    opt = None
    with contextlib.redirect_stdout(io.StringIO()):
        if method in ("psgd_whiten", "psgd_whiten_m"):
            opt = li.KronWhiten([W], preconditioner_max_skew=float("inf"), preconditioner_init_scale=None,
                                lr_params=lr, lr_preconditioner=PLR, betaL=0.9, damping=1e-9, momentum=mu,
                                grad_clip_max_amp=float("inf"), whiten_grad=(method == "psgd_whiten"), dQ="Q0.5EQ1.5")
        elif method == "psgd_newton":
            opt = li.KronNewton([W], preconditioner_max_skew=float("inf"), preconditioner_init_scale=None,
                                lr_params=lr, lr_preconditioner=PLR, betaL=0.9, damping=1e-9, momentum=0.9,
                                grad_clip_max_norm=float("inf"), exact_hessian_vector_product=True, dQ="Q0.5EQ1.5")
    losses = np.empty(steps + 1)
    losses[0] = excess()
    for t in range(steps):
        s_t = 1.0 if schedule == "const" else 0.5 * (1.0 + np.cos(np.pi * t / steps))   # cosine to zero, no warm-up
        X.copy_(Bh @ torch.randn(M, BATCH, generator=gen))
        Eps.copy_(SIGMA_Y * torch.randn(N, BATCH, generator=gen))
        if opt is not None:
            opt.lr_params = lr * s_t
            opt.step(closure)
        else:
            with torch.enable_grad():
                loss = closure()
                (G,) = torch.autograd.grad(loss, [W])
            with torch.no_grad():
                if method == "sgd":
                    m = mu * state.get("m", torch.zeros_like(G)) + G
                    state["m"] = m
                    step = m
                elif method == "adam":
                    m = mu * state.get("m", torch.zeros_like(G)) + (1 - mu) * G
                    v = 0.999 * state.get("v", torch.zeros_like(G)) + 0.001 * G * G
                    state["m"], state["v"] = m, v
                    step = (m / (1 - mu ** (t + 1))) / (torch.sqrt(v / (1 - 0.999 ** (t + 1))) + 1e-8)
                elif method == "muon":
                    m = mu * state.get("m", torch.zeros_like(G)) + G
                    state["m"] = m
                    U, _, Vt = torch.linalg.svd(G + mu * m, full_matrices=False)
                    step = U @ Vt
                elif method == "newton":
                    step = Ainv @ G @ Binv
                elif method == "rot_newton":
                    Phi, _, _, _ = slowest_descent_update(Ainv.numpy(), G.numpy(), Binv.numpy(), sweeps=30)
                    step = torch.tensor(Phi)
                else:
                    raise ValueError(method)
                W.sub_(lr * s_t * step)
        losses[t + 1] = excess()
        if not np.isfinite(losses[t + 1]) or losses[t + 1] > 1e12:
            losses[t + 1:] = np.inf
            break
    return losses


def _job(args):
    method, lr, seed, kappa, steps, schedule, mu = args
    return run(method, lr, seed, kappa, steps, schedule, mu)


def _score(ls: np.ndarray) -> float:
    final = ls[:, -WINDOW:].mean(axis=1)
    return float(np.mean(final)) if np.all(np.isfinite(final)) else float("inf")


def tune(method, grid, kappa, seeds, steps, schedule, pool, momenta=(None,), max_ext=8):
    """Evaluate the grid (× Muon momenta); while the selected rate or momentum sits on an
    edge, extend that axis by one step and evaluate the new points.  Returns
    (scores {(lr, mu): score}, curves {(lr, mu): array}, best (lr, mu), lrs, momenta)."""
    lrs, mus = sorted(float(x) for x in grid), list(momenta)
    scores, curves = {}, {}

    def evaluate():
        todo = [(lr, mu) for lr in lrs for mu in mus if (lr, mu) not in scores]
        jobs = [(method, lr, s, kappa, steps, schedule, 0.9 if mu is None else mu) for (lr, mu) in todo for s in seeds]
        res = pool.map(_job, jobs) if pool is not None else list(map(_job, jobs))
        for i, key in enumerate(todo):
            ls = np.array(res[i * len(seeds):(i + 1) * len(seeds)])
            scores[key], curves[key] = _score(ls), ls
    ratio = RATIO[method]
    for _ in range(max_ext + 1):
        evaluate()
        best = min(scores, key=lambda k: scores[k])
        moved = False
        if best[0] == lrs[0]:
            lrs.insert(0, lrs[0] / ratio); moved = True
        elif best[0] == lrs[-1]:
            lrs.append(lrs[-1] * ratio); moved = True
        if best[1] is not None:
            if best[1] == mus[0] and mus[0] > 0.05:
                mus.insert(0, round(mus[0] - 0.1, 4)); moved = True
            elif best[1] == mus[-1] and mus[-1] < 0.9995:
                mus.append(round(1 - (1 - mus[-1]) / 2, 4)); moved = True
        if not moved:
            break
    return scores, curves, best, lrs, mus


def main(quick: bool = False, only: list[str] | None = None, steps: int | None = None, tag: str = "",
         schedule: str = "const", workers: int = 1) -> None:
    import multiprocessing as mp
    seeds = SEEDS[:2] if quick else SEEDS
    steps = 300 if quick else (steps or STEPS)
    grids = {k: v for k, v in ({**GRIDS, **GRIDS_EXTRA} if "--with-momentum-whitening" in sys.argv else GRIDS).items()
             if (only is None or k in only)}
    sched_sfx = "" if schedule == "const" else f"_{schedule}"
    rot_anchor, anchors, anchor_file = None, None, None
    if steps > STEPS:
        # at the long budget every method starts from its 800-step selection (same schedule if that run exists, else the constant-rate one): rate × ratio^k,
        # k = -6..2 (rotated Newton: ×{1/8, 1/4, 1/2, 1, 2}), momentum from its 800-step value and the
        # starting-list neighbours; the edge rule then extends wherever needed
        ref = os.path.join(ASSETS, f"slowest_descent_bench{sched_sfx}.json")
        if not os.path.exists(ref):              # no 800-step run of this schedule: anchor on the constant-rate one
            ref = os.path.join(ASSETS, "slowest_descent_bench.json")
        if os.path.exists(ref):
            anchor_file = os.path.basename(ref)
            st = json.load(open(ref))["settings"]
            anchors = {k: {m: (r["best_lr"], r.get("best_momentum")) for m, r in v["methods"].items()} for k, v in st.items()}
            rot_anchor = {k: v["rot_newton"][0] for k, v in anchors.items() if "rot_newton" in v}
    out = {"protocol": {"N": N, "M": M, "batch": BATCH, "sigma_y": SIGMA_Y, "steps": steps, "window": WINDOW, "seeds": seeds,
                        "schedule": schedule, "precond_lr": PLR, "momentum_swept": list(MOMENTUM_SWEPT), "momenta_start": MUON_MOMENTA,
                        "fixed_momentum": {"psgd_newton": 0.9, "newton": 0.0, "rot_newton": 0.0},
                        "start_grids": {k: [float(x) for x in v] for k, v in grids.items()},
                        "rot_newton_anchor": rot_anchor, "anchor_file": anchor_file, "edge_rule": "extend the selected axis by one grid step until interior"},
           "settings": {}}
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    t0 = time.time()
    for sname, kappa in SETTINGS.items():
        out["settings"][sname] = {"kappa": kappa, "methods": {}}
        for method, grid in grids.items():
            momenta = MUON_MOMENTA if method in MOMENTUM_SWEPT else (None,)
            if method == "rot_newton" and rot_anchor is not None:
                grid = rot_anchor[sname] * np.array([0.125, 0.25, 0.5, 1.0, 2.0])

            scores, curves, best, lrs, mus = tune(method, grid, kappa, seeds, steps, schedule, pool, momenta)
            ls = curves[best]
            final = ls[:, -WINDOW:].mean(axis=1)
            rec = {
                "best_lr": best[0], "final_mean": float(final.mean()), "final_std": float(final.std(ddof=1)),
                "final_per_seed": [float(x) for x in final], "grid_final": [float(x) for x in lrs],
                "grid": {f"{lr:.5g}": scores[(lr, best[1])] for lr in lrs if (lr, best[1]) in scores},
                "curve_median": np.median(ls, axis=0).tolist(),
                "curve_q25": np.quantile(ls, 0.25, axis=0).tolist(),
                "curve_q75": np.quantile(ls, 0.75, axis=0).tolist(),
            }
            if best[1] is not None:
                rec["best_momentum"] = best[1]
                rec["momentum_grid"] = {f"{mu:g}": {f"{lr:.5g}": scores[(lr, mu)] for lr in lrs if (lr, mu) in scores} for mu in mus}
            out["settings"][sname]["methods"][method] = rec
            mu_s = f" mu {best[1]}" if best[1] is not None else ""
            print(f"[{time.time() - t0:7.1f}s] {schedule} {steps} {sname:9s} {method:14s} best lr {best[0]:.4g}{mu_s}  "
                  f"final {final.mean():.4e} ± {final.std(ddof=1):.1e}  grid [{lrs[0]:.3g}, {lrs[-1]:.3g}] x{len(lrs)}", flush=True)
    if pool is not None:
        pool.close()
    os.makedirs(ASSETS, exist_ok=True)
    suffix = "_quick" if quick else ("_long" if steps > STEPS else "") + sched_sfx + (f"_{tag}" if tag else "")
    if only is not None and "--update" in sys.argv:
        # rerun only the listed methods and replace them in the existing output (e.g. after widening a grid rule)
        path = os.path.join(ASSETS, f"slowest_descent_bench{suffix}.json")
        old = json.load(open(path))
        for sname in out["settings"]:
            old["settings"][sname]["methods"].update(out["settings"][sname]["methods"])
        old["protocol"].setdefault("updated_methods", []).extend(only)
        out = old
    elif only is not None and not tag:
        return
    with open(os.path.join(ASSETS, f"slowest_descent_bench{suffix}.json"), "w") as fh:
        json.dump(out, fh)
    plot(out, os.path.join(ASSETS, f"slowest_descent_bench{suffix}.png"))


def plot(out: dict, path: str) -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG, "axes.edgecolor": C_TEXT,
                         "text.color": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#c9c3bb", "grid.linewidth": 0.6,
                         "font.family": "sans-serif", "font.size": 11, "savefig.dpi": 200})
    # stacked panels so text stays legible at the blog's ~730 px column width
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 8.6))
    pr = out["protocol"]
    for ax, (sname, sd) in zip(axes, out["settings"].items()):
        for method in pr["start_grids"]:
            r = sd["methods"][method]
            med = np.array(r["curve_median"])
            ks = np.arange(len(med))
            ax.semilogy(ks, med, color=COLORS[method], lw=2.1 if method.startswith("psgd") else 1.5,
                        ls="--" if method == "newton" else "-", label=f"{LABELS[method]}  ({r['final_mean']:.3g})")
            ax.fill_between(ks, np.array(r["curve_q25"]), np.array(r["curve_q75"]), color=COLORS[method], alpha=0.14, lw=0)
        ax.set_ylabel("population excess risk\n(median, IQR over seeds)")
        ax.set_title(f"cond(A) = cond(B) = {sd['kappa']:g}", fontsize=12)
        ax.grid(True, which="both", alpha=0.5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 30)          # headroom so the legend sits above the curves
        ax.legend(frameon=False, fontsize=10, loc="upper right")
    axes[-1].set_xlabel("step")
    fig.suptitle(f"batch {pr['batch']}, σ_y = {pr['sigma_y']}, {pr['steps']} steps, "
                 f"{'constant rate' if pr.get('schedule', 'const') == 'const' else 'cosine decay'}", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def table() -> None:
    """Print the post's tables from the committed JSONs, with paired (same-seed) ratios Muon / KronWhiten."""
    order = ["newton", "psgd_newton", "psgd_whiten", "rot_newton", "muon", "sgd", "adam"]
    for fname in ["slowest_descent_bench.json", "slowest_descent_bench_long.json", "slowest_descent_bench_cosine.json",
                  "slowest_descent_bench_long_cosine.json"]:
        path = os.path.join(ASSETS, fname)
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        print(f"\n{fname}: {d['protocol']['steps']} steps, {d['protocol'].get('schedule', 'const')}")
        for m in order:
            cells = []
            for sname, sd in d["settings"].items():
                r = sd["methods"].get(m)
                if r is None:
                    cells.append("-"); continue
                mu = f", μ {r['best_momentum']:g}" if r.get("best_momentum") is not None else ""
                cells.append(f"{r['final_mean']:.4g} ± {r['final_std']:.2g} (lr {r['best_lr']:.2g}{mu})")
            print(f"  {m:12s} " + "  |  ".join(cells))
        for sname, sd in d["settings"].items():
            mw = sd["methods"]
            if "muon" in mw and "psgd_whiten" in mw:
                rat = np.array(mw["muon"]["final_per_seed"]) / np.array(mw["psgd_whiten"]["final_per_seed"])
                print(f"  {sname}: Muon / KronWhiten per seed {np.round(rat, 3).tolist()}  mean {rat.mean():.3f} ± {rat.std(ddof=1):.3f}")


if __name__ == "__main__":
    only, steps, tag, schedule, workers = None, None, "", "const", 1
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a.startswith("--only="):
            only = a.split("=", 1)[1].split(",")
        if a == "--steps":
            steps = int(args[i + 1])
        if a == "--tag":
            tag = args[i + 1]
        if a == "--schedule":
            schedule = args[i + 1]
        if a == "--workers":
            workers = int(args[i + 1])
    if "--table" in sys.argv:
        table()
    elif "--plot" in sys.argv:   # plot-only from the saved JSON (same --steps/--schedule/--tag naming)
        suffix = ("_long" if (steps or STEPS) > STEPS else "") + ("" if schedule == "const" else f"_{schedule}") + (f"_{tag}" if tag else "")
        plot(json.load(open(os.path.join(ASSETS, f"slowest_descent_bench{suffix}.json"))),
             os.path.join(ASSETS, f"slowest_descent_bench{suffix}.png"))
    else:
        main(quick="--quick" in sys.argv, only=only, steps=steps, tag=tag, schedule=schedule, workers=workers)
