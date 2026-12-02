#!/usr/bin/env python3
"""Figure for the SOAP / KL-SOAP / PSGD post: 5k-step validation loss per seed (60M decoder, TPU v5p).
Values from assets/images/tpu_div_summary.json. Output: assets/images/soap_klsoap_psgd.png"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(here, "../../assets/images/tpu_div_summary.json")))
k = d["klsoap"]
rows = [  # label, seeds, is_psgd
    ("Muon, matched recipe", [2.9406, 2.9431, 2.9442], False),
    ("KL-Shampoo", [2.9462, 2.9357, 2.9423], False),
    ("SOAP, original order", k["original_soap_order_5k_lr4e-3_seeds"], False),
    ("KL-SOAP (Khona et al.)", [k["5k_lr4e-3_seeds"][s] for s in "012"], False),
    ("KL-SOAP, RMS start", k["rmsinit_5k_lr4e-3_seeds"], False),
    ("PSGD EQ", d["momentum_5k"]["ema_baseline_lr4e-3"], True),
    ("PSGD EQ, Nesterov", d["momentum_5k"]["nesterov_nu0.95_lr4e-3"], True),
]
BG, PS, CMP = "#e8e4df", "#7a3535", "#4c5159"
fig, ax = plt.subplots(figsize=(7.2, 3.6), facecolor=BG)
ax.set_facecolor(BG)
for i, (lab, v, ps) in enumerate(rows):
    c = PS if ps else CMP
    ax.scatter(v, [i] * 3, color=c, s=22, alpha=0.75, zorder=3)
    m = sum(v) / 3
    ax.plot([m, m], [i - 0.28, i + 0.28], color=c, lw=2.2, zorder=4)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
ax.invert_yaxis(); ax.set_xlabel("validation loss at 5k steps (dots: seeds, bar: mean)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#cfc8c0", lw=0.6, zorder=0)
fig.tight_layout()
fig.savefig(os.path.join(here, "../../assets/images/soap_klsoap_psgd.png"), dpi=200, facecolor=BG)
