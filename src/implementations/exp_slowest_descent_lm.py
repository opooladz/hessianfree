#!/usr/bin/env python3
"""Whole-model optimizer comparison on the symmetry post's small language model,
for the post "Orthogonal Slowest Descent Is Point-Mass Whitening".

Model and data are the symmetry post's harness (exp_symmetry_lm.py): a word-level
GPT on tiny-shakespeare, vocab 4096, d = 64, 2 layers, 4 heads, block 64, batch
32, 1500 steps with warm-up and cosine decay, validation loss on a fixed set of
10 batches every 100 steps.  Unlike that post, which varied only the optimizer of
the two vocabulary matrices, here the optimizer of the WHOLE model varies:

  adamw            AdamW on every parameter
  muon_adamw       the standard recipe: Muon (Newton–Schulz polar of the momentum,
                   β = 0.95) on the body matrices, AdamW on embeddings, head and
                   vectors (vocabulary rate = the symmetry post's tuned AdamW rate)
  muon_all         Muon on the body and the polar map on the vocabulary matrices
                   too (the symmetry post's best vocabulary map, RightPolarGradM),
                   AdamW on vectors
  psgd_whiten      Li's KronWhiten (psgd.py) on every parameter: dense factors on
                   both sides of the body matrices, diagonal on the 4096 side of the
                   vocabulary matrices (preconditioner_max_size 1024), momentum
                   0.95 whitened, RMS clip 1, chart Q0.5EQ1.5
  psgd_whiten_grad the same, whitening the gradient instead of the momentum
  psgd_onesided    the dials post's KronWhitenPlus with a scalar factor on the
                   4096 side of the vocabulary matrices (the one-sided family the
                   symmetry post found best there), dense elsewhere
  psgd_newton_fd   Li's KronNewton on every parameter with finite-difference
                   Hessian-vector products (the harness's fused attention has no
                   double backward), momentum 0.95
  psgd_onesided_c  the same with the LM head fitted on the centred signal
                   (centered_axis = 0: the symmetry post's quotient fit, the map
                   Muon-everywhere uses on the head through row centring)
  psgd_onesided_g  the one-sided variant with per-group rates: one fitter on the
                   two vocabulary matrices at rate lr, one on the body matrices
                   and vectors at rate lr_body (Muon-everywhere also has separate
                   vocabulary and body rates, and the polar map's per-entry size
                   is shape dependent, so a single whitened rate handicaps PSGD)
  psgd_newton      Li's KronNewton with EXACT Hessian-vector products: the fused
                   attention kernel is swapped for the same computation written
                   out (softmax(QKᵀ/√d)V with the causal mask), which supports
                   double backward; momentum 0.95, preconditioned-gradient norm
                   clip 1.0 (Li's trust-region option)

Protocol.  Every optimizer's learning rate (and, for the PSGD fitters, the
preconditioner rate) is selected on seed 0 from the grids below by the mean of
the last two validation evaluations (steps 1400 and 1499); the selected
configuration is then run on seeds 0, 1, 2.  A second tuning round for the PSGD
fitters (momentum, damping, clip, chart, finer rates; --extra grid file, --tag
cache suffix) is merged by --report, which selects over every configuration
tried and reports how many each optimizer had.  Results are cached per optimizer in
assets/images/slowest_descent_lm_cache/ and merged by --report into
assets/images/slowest_descent_lm.json and .png.

Run:  python3.13 exp_slowest_descent_lm.py --only=adamw,muon_adamw   (sweep + 3 seeds)
      python3.13 exp_slowest_descent_lm.py --report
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
import exp_symmetry_lm as H  # noqa: E402
import psgd as li  # noqa: E402
import psgd_plus as pp  # noqa: E402

if "SD_THREADS" in os.environ:                    # the harness sets 4 threads at import; allow fewer on a shared machine
    torch.set_num_threads(int(os.environ["SD_THREADS"]))

ASSETS = os.path.join(HERE, "..", "..", "assets", "images")
CACHE = os.path.join(ASSETS, "slowest_descent_lm_cache")
C_BG, C_TEXT = "#e8e4df", "#12151a"
C_PSGD, C_MUON, C_RMNP, C_ADAM, C_HYB = "#7a3535", "#4c5159", "#9299a3", "#b8a06a", "#a05656"

STEPS, EVAL_EVERY, BETA = H.STEPS, H.EVAL_EVERY, H.BETA
LR_ADAM_REST, LR_ADAM_VOCAB, LR_POLAR_VOCAB = H.LR_ADAMW, H.BEST["adamw"], H.BEST["rightspec"]
CHAR = False


def set_char_mode() -> None:
    """Character-level tokenisation of the same text (65 symbols, 1.1M tokens, five
    times the word-level count): the model no longer overfits at this size, so
    longer horizons are meaningful.  The vocabulary matrices become 65 × 64, so
    Muon everywhere uses its body rate on them too and AdamW its rest rate."""
    global CHAR, LR_ADAM_VOCAB
    CHAR = True
    text = open(H.DATA).read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    ntrain = int(0.95 * len(data))
    H.VOCAB = len(chars)
    H.train_data, H.val_data = data[:ntrain], data[ntrain:]
    LR_ADAM_VOCAB = LR_ADAM_REST

GRIDS = {
    "adamw": [{"lr": lr} for lr in (1e-3, 1.8e-3, 3.2e-3, 5.6e-3, 1e-2, 1.8e-2)],
    "muon_adamw": [{"lr": lr} for lr in (0.01, 0.02, 0.04)],
    "muon_all": [{"lr": lr} for lr in (0.01, 0.02, 0.04)],
    "psgd_whiten": [{"lr": lr, "plr": plr} for lr in (2e-4, 4e-4, 8e-4, 1.6e-3, 3.2e-3) for plr in (0.1, 0.3)],
    "psgd_whiten_grad": [{"lr": lr, "plr": plr} for lr in (2e-4, 4e-4, 8e-4, 1.6e-3, 3.2e-3) for plr in (0.1, 0.3)],
    "psgd_onesided": [{"lr": lr, "plr": 0.5} for lr in (2e-4, 4e-4, 8e-4, 1.6e-3, 3.2e-3)],
    "psgd_newton_fd": [{"lr": lr, "plr": 0.1} for lr in (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2)],
    "psgd_newton": [{"lr": lr, "plr": 0.1} for lr in (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2)],
    "psgd_onesided_c": [{"lr": lr, "plr": 0.5, "beta": 0.9} for lr in (4e-4, 8e-4)],
    "psgd_onesided_g": [{"lr": 6e-4, "lr_body": lb, "plr": 0.5} for lb in (2e-3, 4e-3, 8e-3, 1.6e-2)],
}
LABELS = {
    "adamw": "AdamW (all parameters)", "muon_adamw": "Muon + AdamW (standard recipe)", "muon_all": "Muon everywhere (polar on vocab too)",
    "psgd_whiten": "PSGD KronWhiten, momentum (Li)", "psgd_whiten_grad": "PSGD KronWhiten, gradient (Li)",
    "psgd_onesided": "PSGD KronWhitenPlus, one-sided vocab (dials post)", "psgd_newton_fd": "PSGD KronNewton, FD Hvp (Li)",
    "psgd_newton": "PSGD KronNewton, exact Hvp (Li)", "psgd_onesided_c": "PSGD KronWhitenPlus, one-sided vocab, centred head",
    "psgd_onesided_g": "PSGD KronWhitenPlus, one-sided vocab, per-group rates",
}
COLORS = {"adamw": "#c9b892", "muon_adamw": C_RMNP, "muon_all": C_MUON, "psgd_whiten": C_PSGD, "psgd_whiten_grad": C_HYB,
          "psgd_onesided": "#5a2323", "psgd_newton_fd": "#b06b4a", "psgd_newton": "#8c4a2a", "psgd_onesided_c": "#7a3535", "psgd_onesided_g": "#4a1f1f"}


def _manual_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    """softmax(q kᵀ/√d) v with the causal mask, written out so that autograd can
    differentiate it twice (the fused CPU kernel cannot)."""
    d = q.shape[-1]
    att = (q @ k.transpose(-2, -1)) * (scale if scale is not None else d ** -0.5)
    if is_causal:
        T = q.shape[-2]
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        att = att.masked_fill(~mask, float("-inf"))
    if attn_mask is not None:
        att = att + attn_mask if attn_mask.dtype != torch.bool else att.masked_fill(~attn_mask, float("-inf"))
    return torch.softmax(att, dim=-1) @ v


def run(opt: str, cfg: dict, seed: int) -> list[tuple[int, float]]:
    torch.manual_seed(1234 + seed)
    if opt == "psgd_newton":
        import torch.nn.functional as F_
        F_.scaled_dot_product_attention = _manual_sdpa          # the harness calls F.scaled_dot_product_attention
    model = H.make_model(1234 + seed)
    if cfg.get("fp64"):                            # precision ablation: the whole model, and so the FD path, in float64
        model = model.double()
    vocab, body, rest = model.groups()
    allp = vocab + body + rest
    g = torch.Generator().manual_seed(seed)
    batch = {}

    def new_batch():
        batch["xy"] = H.get_batch("train", g)

    def closure():                       # pure within a step: the batch is drawn once per step
        x, y = batch["xy"]
        return model(x, y)

    adam_groups = []
    muon_params, muon_bufs, polar_vocab = [], [], False
    psgd, psgd2, psgd3 = None, None, None
    if opt == "adamw":
        adam_groups = [(torch.optim.AdamW(allp, lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.0), cfg["lr"])]
    elif opt in ("muon_adamw", "muon_all"):
        # per-group rates (optional cfg keys): lr = Muon body rate; lr_vocab = the vocabulary group's rate (AdamW for
        # muon_adamw, the polar map for muon_all); lr_rest = AdamW rate on vectors; lr_adam sets both AdamW groups
        lr_rest = cfg.get("lr_rest", cfg.get("lr_adam", LR_ADAM_REST))
        muon_params, muon_bufs = body, [torch.zeros_like(p) for p in body]
        adam_groups = [(torch.optim.AdamW(rest, lr=lr_rest, betas=(0.9, 0.95), weight_decay=0.0), lr_rest)]
        if opt == "muon_adamw":
            lr_v = cfg.get("lr_vocab", cfg.get("lr_adam", LR_ADAM_VOCAB))
            adam_groups.append((torch.optim.AdamW(vocab, lr=lr_v, betas=(0.9, 0.95), weight_decay=0.0), lr_v))
        else:
            polar_vocab = True
            vocab_bufs = [torch.zeros(p.shape, dtype=torch.float64) for p in vocab]
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            beta = cfg.get("beta", BETA)
            clip = cfg.get("clip", 1.0)
            dQ = cfg.get("dQ", "Q0.5EQ1.5")
            if opt in ("psgd_whiten", "psgd_whiten_grad"):
                # optional cfg "lr_other": two fitters, the body matrices at lr and the vocabulary matrices and
                # vectors at lr_other (the same two-rate split as Muon + AdamW)
                two = "lr_other" in cfg
                kw = dict(preconditioner_max_size=cfg.get("max_size", 1024), preconditioner_max_skew=float("inf"), preconditioner_init_scale=None,
                          lr_preconditioner=cfg["plr"], betaL=cfg.get("betaL", 0.9), damping=cfg.get("damping", 1e-5), momentum=beta,
                          grad_clip_max_amp=clip, whiten_grad=(opt == "psgd_whiten_grad"), dQ=dQ)
                psgd = li.KronWhiten(body if two else allp, lr_params=cfg["lr"], **kw)
                if two:
                    psgd2 = li.KronWhiten(vocab + rest, lr_params=cfg["lr_other"], **kw)
            elif opt in ("psgd_onesided", "psgd_onesided_c", "psgd_onesided_g"):
                opts = {id(p): pp.PlusOptions(factor_types=["scalar", "dense"], centered_axis=(0 if (opt == "psgd_onesided_c" and j == 1) else None))
                        for j, p in enumerate(vocab)}
                group = vocab if opt == "psgd_onesided_g" else allp
                psgd = pp.KronWhitenPlus(group, opts, preconditioner_init_scale=cfg.get("init_scale", 1.0), preconditioner_max_size=1024, preconditioner_max_skew=float("inf"),
                                         lr_params=cfg["lr"], lr_preconditioner=cfg["plr"], betaL=cfg.get("betaL", 0.9), damping=cfg.get("damping", 0.0), momentum=beta,
                                         grad_clip_max_amp=clip, whiten_grad=False, dQ=dQ)
                if opt == "psgd_onesided_g" and "lr_rest" in cfg:
                    # three groups (vocabulary, body matrices, vectors), each its own fitter and rate: the same
                    # three-rate freedom Muon everywhere has (vocabulary polar, body polar, AdamW on vectors)
                    psgd3 = pp.KronWhitenPlus(rest, {}, preconditioner_init_scale=cfg.get("init_scale", 1.0), preconditioner_max_size=1024, preconditioner_max_skew=float("inf"),
                                              lr_params=cfg["lr_rest"], lr_preconditioner=cfg["plr"], betaL=cfg.get("betaL", 0.9), damping=cfg.get("damping", 0.0), momentum=beta,
                                              grad_clip_max_amp=clip, whiten_grad=False, dQ=dQ)
                if opt == "psgd_onesided_g":
                    psgd2 = pp.KronWhitenPlus(body + ([] if "lr_rest" in cfg else rest), {}, preconditioner_init_scale=cfg.get("init_scale", 1.0), preconditioner_max_size=1024, preconditioner_max_skew=float("inf"),
                                              lr_params=cfg["lr_body"], lr_preconditioner=cfg["plr"], betaL=cfg.get("betaL", 0.9), damping=cfg.get("damping", 0.0), momentum=beta,
                                              grad_clip_max_amp=clip, whiten_grad=False, dQ=dQ)
            elif opt == "psgd_newton_fd":
                psgd = li.KronNewton(allp, preconditioner_max_size=1024, preconditioner_max_skew=float("inf"), preconditioner_init_scale=None,
                                     lr_params=cfg["lr"], lr_preconditioner=cfg["plr"], betaL=cfg.get("betaL", 0.9), damping=cfg.get("damping", 1e-5), momentum=beta,
                                     grad_clip_max_norm=cfg.get("clip_norm", float("inf")), exact_hessian_vector_product=False, dQ=dQ)
                if "delta" in cfg:                 # FD probe scale; psgd.py's default is sqrt(machine eps) of the parameter dtype
                    psgd._delta_param_scale = cfg["delta"]
            elif opt == "psgd_newton":
                psgd = li.KronNewton(allp, preconditioner_max_size=1024, preconditioner_max_skew=float("inf"), preconditioner_init_scale=None,
                                     lr_params=cfg["lr"], lr_preconditioner=cfg["plr"], betaL=cfg.get("betaL", 0.9), damping=cfg.get("damping", 1e-5), momentum=beta,
                                     grad_clip_max_norm=cfg.get("clip_norm", 1.0), exact_hessian_vector_product=True, dQ=dQ)
            else:
                raise ValueError(opt)
    curve = []
    for t in range(STEPS):
        s = H.sched(t)
        new_batch()
        if psgd2 is not None:
            # two fitters, one batch: each instance evaluates the closure on the same cached batch
            psgd.lr_params = cfg["lr"] * s
            psgd2.lr_params = cfg["lr_other" if "lr_other" in cfg else "lr_body"] * s
            psgd.step(closure)
            psgd2.step(closure)
            if psgd3 is not None:
                psgd3.lr_params = cfg["lr_rest"] * s
                psgd3.step(closure)
        elif psgd is not None:
            psgd.lr_params = cfg["lr"] * s
            psgd.step(closure)
        else:
            loss = closure()
            for p in allp:
                p.grad = None
            loss.backward()
            with torch.no_grad():
                for p, buf in zip(muon_params, muon_bufs):
                    buf.mul_(BETA).add_(p.grad, alpha=1 - BETA)
                    p.sub_(cfg["lr"] * s * H.ns5(buf))
                if polar_vocab:
                    for j, (p, buf) in enumerate(zip(vocab, vocab_bufs)):
                        head = j == 1
                        buf.mul_(BETA).add_(p.grad.double(), alpha=1 - BETA)
                        u = H.rightspec_step(H.center_rows(buf) if head else buf, 0.0)
                        if head:
                            u = H.center_rows(u)
                        p.sub_((cfg.get("lr_vocab", cfg["lr"] if CHAR else LR_POLAR_VOCAB) * s * u).to(p.dtype))
            for o, base in adam_groups:
                for grp in o.param_groups:
                    grp["lr"] = base * s
                o.step()
        if t % EVAL_EVERY == 0 or t == STEPS - 1:
            v = H.val_loss(model)
            curve.append((t, v))
            if not np.isfinite(v):
                curve.append((STEPS - 1, float("inf")))
                break
    return curve


def score(curve) -> float:
    vals = [v for _, v in curve[-2:]]
    return float(np.mean(vals)) if np.all(np.isfinite(vals)) else float("inf")


def set_steps(n: int) -> None:
    global STEPS
    STEPS = n
    H.STEPS = n                                   # the harness's cosine schedule reads H.STEPS


def main_opt(opt: str, seeds=(0, 1, 2), tag: str = "") -> None:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{opt}{tag}.json")
    rec = json.load(open(path)) if os.path.exists(path) else {"sweep": [], "runs": {}}
    done = {json.dumps(r["cfg"], sort_keys=True) for r in rec["sweep"]}
    t0 = time.time()
    for cfg in GRIDS[opt]:
        key = json.dumps(cfg, sort_keys=True)
        if key in done:
            continue
        curve = run(opt, cfg, 0)
        rec["sweep"].append({"cfg": cfg, "score": score(curve), "curve": curve})
        json.dump(rec, open(path, "w"))
        print(f"[{time.time() - t0:6.0f}s] sweep {opt:16s} {cfg}: {score(curve):.4f}", flush=True)
    best = min(rec["sweep"], key=lambda r: r["score"])
    rec["best_cfg"] = best["cfg"]
    for seed in seeds:
        key = str(seed)
        if key in rec["runs"] and rec["runs"][key]["cfg"] == best["cfg"]:
            continue
        curve = best["curve"] if seed == 0 else run(opt, best["cfg"], seed)
        rec["runs"][key] = {"cfg": best["cfg"], "curve": curve, "score": score(curve)}
        json.dump(rec, open(path, "w"))
        print(f"[{time.time() - t0:6.0f}s] bench {opt:16s} seed {seed}: {score(curve):.4f}", flush=True)
    finals = [rec["runs"][str(s)]["score"] for s in seeds]
    print(f"{opt}: best {best['cfg']}  val {np.mean(finals):.4f} ± {np.std(finals, ddof=1):.4f}", flush=True)


def report(steps_tag: str = "") -> None:
    out = {"protocol": {"steps": STEPS, "eval_every": EVAL_EVERY, "score": f"mean of the last two validation losses (steps {STEPS - 100} and {STEPS - 1})",
                        "grids": GRIDS, "vocab_rates": {"adamw": LR_ADAM_VOCAB, "polar": LR_POLAR_VOCAB, "rest_adamw": LR_ADAM_REST}}, "optimizers": {}}
    import glob
    for opt in GRIDS:
        if steps_tag:
            files = sorted(glob.glob(os.path.join(CACHE, f"{opt}{steps_tag}*.json")))
        else:
            files = sorted(glob.glob(os.path.join(CACHE, f"{opt}.json")) + glob.glob(os.path.join(CACHE, f"{opt}_r*.json")))
        recs = [json.load(open(f)) for f in files]
        recs = [r for r in recs if r.get("runs") and "best_cfg" in r]
        if not recs:
            continue
        rec = min(recs, key=lambda r: r["runs"]["0"]["score"] if "0" in r["runs"] else float("inf"))   # the round whose selected configuration is best
        rec = dict(rec)
        rec["sweep"] = [x for r in recs for x in r["sweep"]]                                              # every configuration tried, all rounds
        finals = [r["score"] for r in rec["runs"].values()]
        curves = np.array([[v for _, v in r["curve"]] for r in rec["runs"].values() if len(r["curve"]) == len(rec["runs"]["0"]["curve"])])
        out["optimizers"][opt] = {"best_cfg": rec["best_cfg"], "final_mean": float(np.mean(finals)), "final_std": float(np.std(finals, ddof=1)) if len(finals) > 1 else 0.0,
                                  "finals": finals, "sweep": [{"cfg": r["cfg"], "score": r["score"]} for r in rec["sweep"]],
                                  "steps": [t for t, _ in rec["runs"]["0"]["curve"]], "curve_mean": curves.mean(axis=0).tolist()}
    suffix = ("_char" if CHAR else "") + (f"_s{STEPS}" if STEPS != H.STEPS or CHAR else "")
    out["protocol"]["char_level"] = CHAR
    json.dump(out, open(os.path.join(ASSETS, f"slowest_descent_lm{suffix}.json"), "w"))
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": C_BG, "axes.facecolor": C_BG, "savefig.facecolor": C_BG, "axes.edgecolor": C_TEXT,
                         "text.color": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT, "ytick.color": C_TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#c9c3bb", "grid.linewidth": 0.6,
                         "font.family": "sans-serif", "font.size": 11, "savefig.dpi": 200})
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ranked = sorted(out["optimizers"].items(), key=lambda kv: kv[1]["final_mean"])
    best_psgd = next((k for k, _ in ranked if k.startswith("psgd")), None)
    style_of = {                      # the two Muon lines and AdamW on top in dashed/dotted styles; the best PSGD line bold; the rest thin
        "muon_all": dict(color=C_MUON, lw=2.8, ls="--", zorder=12),
        "muon_adamw": dict(color=C_MUON, lw=2.0, ls=":", zorder=11),
        "adamw": dict(color=C_ADAM, lw=2.0, ls=":", zorder=10),
    }
    shades = iter(["#a05656", "#c0736f", "#8c4a2a", "#b06b4a", "#c9a08c", "#6b3a3a", "#d4a5a5"])
    for opt, r in ranked:
        if opt in style_of:
            st = style_of[opt]
        elif opt == best_psgd:
            st = dict(color=C_PSGD, lw=2.8, ls="-", zorder=9)
        else:
            st = dict(color=next(shades), lw=1.3, ls="-", zorder=3, alpha=0.9)
        ax.plot(r["steps"], r["curve_mean"], label=f"{LABELS[opt]}  ({r['final_mean']:.3f} ± {r['final_std']:.3f})", **st)
    ax.set_xlabel("step")
    ax.set_ylabel("validation loss (mean of 3 seeds)")
    if not CHAR:
        ax.set_ylim(4.7, 6.2)
    ax.set_title(f"{'character' if CHAR else 'word'}-level GPT on tiny-shakespeare, whole-model optimizers, {STEPS} steps", fontsize=10.5)
    if CHAR:                          # zoom on the converged region; the first 200 steps fall from 4.2
        lo = min(min(r["curve_mean"]) for r in out["optimizers"].values())
        ax.set_ylim(lo - 0.04, lo + 0.45)
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, f"slowest_descent_lm{suffix}.png"), bbox_inches="tight")
    for opt, r in sorted(out["optimizers"].items(), key=lambda kv: kv[1]["final_mean"]):
        print(f"{opt:16s} {r['best_cfg']}  {r['final_mean']:.4f} ± {r['final_std']:.4f}")


if __name__ == "__main__":
    only = None
    for a in sys.argv[1:]:
        if a.startswith("--only="):
            only = a.split("=", 1)[1].split(",")
        if a.startswith("--extra="):                 # a JSON file {opt: [cfg, ...]}: the grid for a second tuning round (replaces the first-round grid for that run)
            for k, v in json.load(open(a.split("=", 1)[1])).items():
                GRIDS[k] = v
    tag, steps_tag = "", ""
    if "--char" in sys.argv:
        set_char_mode()
        steps_tag = "_char"
    for a in sys.argv[1:]:
        if a.startswith("--tag="):
            tag = a.split("=", 1)[1]
        if a.startswith("--steps="):
            set_steps(int(a.split("=", 1)[1]))
            steps_tag += f"_s{STEPS}"
    if "--char" in sys.argv and "_s" not in steps_tag:
        steps_tag += f"_s{STEPS}"
    if "--report" in sys.argv:
        report(steps_tag)
    else:
        for opt in (only or list(GRIDS)):
            main_opt(opt, tag=steps_tag + tag)
