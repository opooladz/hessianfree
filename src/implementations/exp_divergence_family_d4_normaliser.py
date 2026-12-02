"""D4 normaliser check for the KL-Shampoo post: Q0.5EQ1.5 offset from the mode-whitening point with the shipped
sample-correlated step normaliser versus a normaliser frozen from T/3. Prints results; recorded in
assets/images/divergence_family_d4_normaliser.json. Usage: python exp_divergence_family_d4_normaliser.py [T]"""
# Is the 1.5% offset of shipped Q0.5EQ1.5 from the forward-KL point a different fixed point or finite-lr/normaliser bias?
import sys, numpy as np, torch
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_default_dtype(torch.float64)
import exp_divergence_family_core as core
from exp_divergence_family_core import DIV_BY_NAME, fit_kron, flip_flop, rel_frob_P, spd_pow
import psgd as li

def perturbed(m, n, seed=0, eps=0.5, kind="spike"):
    rng = np.random.default_rng(seed)
    Ck = core.kron_population(rng, m, n)
    return torch.tensor(core.departure(Ck, eps, kind, rng)), torch.tensor(Ck)

m, n = 3, 4
C, _ = perturbed(m, n, seed=7, eps=1.0, kind="spike")
Ch = spd_pow(C, 0.5)
tgt_kl = flip_flop(C, m, n)
tgt_li = fit_kron(DIV_BY_NAME["li_q1"], C, m, n)[:2]
print("targets apart", rel_frob_P(tgt_kl, tgt_li))

def run(fn, name, T, lr_fn, betaL, freezeL_after=None, seeds=6, avg="K"):
    out = []; per=[]
    for seed in range(seeds):
        torch.manual_seed(seed)
        QL, ex = li.init_kron(torch.zeros(m, n), 1.0, float("inf"), float("inf"), name)
        gen = torch.Generator().manual_seed(seed)
        acc_a, acc_b, cnt = torch.zeros(m, m), torch.zeros(n, n), 0
        for t in range(T):
            g = Ch @ torch.randn(m * n, generator=gen)
            G = g.reshape(n, m).T.contiguous()
            if freezeL_after is not None and t == freezeL_after:
                # freeze the normaliser: L stays constant from here on (betaL=1 and no max with ell) by monkeypatching
                Lfix = [float(x) for x in QL[1]]
            if freezeL_after is not None and t >= freezeL_after:
                for i in range(len(QL[1])): QL[1][i].data = torch.tensor(Lfix[i]*1e6)  # huge L -> scale lr up below
                fn(QL, ex, G, lr=lr_fn(t)*1e6, betaL=1.0, damping=0.0)
                for i in range(len(QL[1])): QL[1][i].data = torch.tensor(Lfix[i]*1e6)
            else:
                fn(QL, ex, G, lr=lr_fn(t), betaL=betaL, damping=0.0)
            if t > 2 * T // 3 and t % 10 == 0:
                Q = QL[0]
                Pa, Pb = Q[0].T @ Q[0], Q[1].T @ Q[1]
                Pa, Pb = Pa / torch.linalg.det(Pa) ** (1 / m), Pb / torch.linalg.det(Pb) ** (1 / n)
                if avg == "K":
                    acc_a += torch.linalg.inv(Pa @ Pa); acc_b += torch.linalg.inv(Pb @ Pb)
                else:
                    acc_a += Pa; acc_b += Pb
                cnt += 1
        if avg == "K":
            K = core.balance(acc_a / cnt, acc_b / cnt)
        else:
            Pa, Pb = acc_a / cnt, acc_b / cnt
            K = core.balance(torch.linalg.inv(Pa @ Pa), torch.linalg.inv(Pb @ Pb))
        out.append((rel_frob_P(K, tgt_kl), rel_frob_P(K, tgt_li))); print("   seed",seed,out[-1][0],flush=True)
    return np.mean(out, axis=0)

fn = li.update_precond_kron_whiten_q0p5eq1p5
T = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
shipped = lambda t: 0.3 / (1 + t / 2000) ** 0.6
print("shipped schedule, betaL .9      :", run(fn, "Q0.5EQ1.5", T, shipped, 0.9))
small = lambda t: 0.3 / (1 + t / 2000) ** 0.6 * 0.2
print("shipped schedule, L frozen @T/3 :", run(fn, "Q0.5EQ1.5", T, shipped, 0.9, freezeL_after=T // 3))
