"""Build output/echelon_tpu_summary.json from output/echelon_tpu_runs/*.json and output/rerun_1129/echR_*.json (TPU v5p, lm.py 5k-step d512 runs)
for posts/echelon-is-psgd.qmd §7.2.  Every number in that section is in `cells` (tag stem -> per-seed final
held-out loss, mean, sample sd, step time) or in `paired` (seed-paired differences)."""
import glob, json, os, re, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "echelon_tpu_runs")
RUNS2 = os.path.join(HERE, "rerun_1129")   # echR_*: KronWhiten under Echelon's factor (lr grid), tracked-frame LRA seeds
cells = {}
for f in sorted(glob.glob(os.path.join(RUNS, "ech*.json"))) + sorted(glob.glob(os.path.join(RUNS2, "echR*.json"))):
    d = json.load(open(f))
    c = d.get("config", {})
    tag = c.get("tag", os.path.basename(f)[:-5])
    m = re.match(r"(.*)_s(\d+)$", tag)
    stem, seed = (m.group(1), int(m.group(2))) if m else (tag, 0)
    e = cells.setdefault(stem, dict(body_arm=c.get("body_arm"), lr=c.get("lr_muon"), body_shape_mult=c.get("body_shape_mult"),
                                    bk_mom=c.get("bk_mom"), ech_lrp=c.get("ech_lrp"), steps=c.get("steps"),
                                    source=os.path.relpath(os.path.dirname(f), HERE), seeds={}, step_s={}))
    e["seeds"][str(seed)] = d.get("final_val")
    e["step_s"][str(seed)] = d.get("step_time_median_s")
for e in cells.values():
    v = [x for x in e["seeds"].values() if x is not None]
    e["mean"] = st.mean(v) if v else None
    e["sd"] = st.stdev(v) if len(v) > 1 else None
    e["step_s_median"] = st.median([x for x in e["step_s"].values() if x]) if any(e["step_s"].values()) else None


def paired(a, b):
    sa, sb = cells[a]["seeds"], cells[b]["seeds"]
    common = sorted(set(sa) & set(sb))
    d = [sa[s] - sb[s] for s in common]
    return dict(a=a, b=b, seeds=common, diffs=d, mean=st.mean(d), sd=st.stdev(d) if len(d) > 1 else None,
                a_better=sum(x < 0 for x in d))


P = "echA_d512_"
pairs = {
    "lra_resolve_minus_echelon": paired(P + "lra1warm_lr0.0005", P + "echelon_lr0.02"),
    "lra_resolve_minus_echelon_rms": paired(P + "lra1warm_lr0.0005", P + "echelon_rms_lr0.01"),
    "lra_resolve_minus_ech_muon": paired(P + "lra1warm_lr0.0005", P + "ech_muon_lr0.02"),
    "echelon_rms_minus_echelon": paired(P + "echelon_rms_lr0.01", P + "echelon_lr0.02"),
    "lra_track_minus_echelon": paired(P + "lra1_track_lr0.0005", P + "echelon_lr0.02"),
    "lra_track_minus_echelon_rms": paired(P + "lra1_track_lr0.0005", P + "echelon_rms_lr0.01"),
    "lra_track_online_minus_echelon": paired(P + "lra1_track_lrp0.1_lr0.0005", P + "echelon_lr0.02"),
    "lra_track_online_minus_echelon_rms": paired(P + "lra1_track_lrp0.1_lr0.0005", P + "echelon_rms_lr0.01"),
    "kron_nest_anvil_minus_ech_muon_anvil": paired(P + "kron_nest_sm1_lr0.0007", P + "ech_muon_sm1_lr0.02"),
    "kron_inf_ema_anvil_minus_ech_muon": paired(P + "kron_inf_shape_lr0.0007", P + "ech_muon_lr0.02"),
    "kron_inf_ema_anvil_minus_ech_muon_anvil": paired(P + "kron_inf_shape_lr0.0007", P + "ech_muon_sm1_lr0.02"),
}
out = dict(protocol=dict(model="Qwen3-style decoder d512 L8 FF1536 (60M), untied 32k vocab", steps=5000,
                         harness="src/implementations/tpu_bench/lm.py", hardware="one TPU v5p chip per run",
                         shape_mult={"0 (ech_* arms)": "Echelon's own sqrt(max(1, rows/cols)) inside jechelon",
                                     "1": "ANVIL II: lr x sqrt(long/short) (attn 1, gate/up sqrt3=1.73, down 2*sqrt3=3.46 incl. cproj x2)",
                                     "2": "Echelon/Muon convention sqrt(max(1, out/in)) (gate/up 1.73, down 1)"}),
           cells=cells, paired=pairs)
json.dump(out, open(os.path.join(HERE, "echelon_tpu_summary.json"), "w"), indent=1)
for k, v in pairs.items():
    print(f"{k:42s} {v['mean']:+.4f} ± {v['sd']:.4f}  a better on {v['a_better']}/{len(v['seeds'])}")
