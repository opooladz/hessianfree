#!/usr/bin/env python3
"""Noise-isolation control (posts/procrustes-preconditioning.qmd §10, posts/muon-is-psgd.qmd) for the population-vs-polar measurement.
Same Muon char-GPT trajectory as exp_procrustes_pop_vs_polar.py (training stream unchanged:
extra minibatches come from a separate generator). Every LOG steps, at fixed weights, draw K
independent minibatches G_1..G_K plus the training minibatch G_t, and record
  ema    : cos(P_ema G_t, polar G_t), P_ema from EMA(beta=0.99) of past G G^T (the post's measurement)
  same   : cos(P_same G_t, polar G_t), P_same = (mean_i G_i G_i^T)^{-1/2} at the SAME weights (no drift)
  pair   : cos(polar G_1, polar G_2)   (two independent minibatches; noise-only agreement of point masses)
  clean  : cos(P_ema Gbar, polar Gbar), Gbar = mean_i G_i  (K-times larger effective batch)
  rawpair: cos(G_1, G_2)
Writes assets/images/procrustes_noise_control.json (9 runs, ~15 min on 9 CPU processes).
"""
import os, sys, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "images", "procrustes_noise_control.json"))
import exp_rmnp_lm as R
torch.set_num_threads(1)
STEPS=2500; LOG=50; K=16; FROM=200; B_EMA=0.99
def inv_sqrt(S):
    m=S.shape[0]; w,Q=np.linalg.eigh(S+1e-8*np.trace(S)/m*np.eye(m)); return (Q*np.maximum(w,1e-300)**-0.5)@Q.T
def polar(G):
    U,_,Vt=np.linalg.svd(G,full_matrices=False); return U@Vt
def cos(A,B): return float(np.sum(A*B)/(np.linalg.norm(A)*np.linalg.norm(B)))
def sched(t):
    w=min(1.0,(t+1)/R.WARMUP); return w*0.5*(1+np.cos(np.pi*t/STEPS))
def grads(model,mats,x,y):
    loss=model(x,y)
    for p in model.parameters(): p.grad=None
    loss.backward()
    out=[]
    for p in mats:
        G=p.grad.detach().cpu().double().numpy(); out.append(G if G.shape[0]<=G.shape[1] else G.T)
    return out
def run(batch,seed):
    R.BATCH=batch
    model=R.make_model(1234+seed); mats,rest=model.split_params()
    adam=torch.optim.AdamW(rest,lr=R.LR_ADAMW,betas=(0.9,0.95),weight_decay=0.0)
    bufs=[torch.zeros_like(p) for p in mats]
    g=torch.Generator().manual_seed(seed); gx=torch.Generator().manual_seed(10_000+seed)
    S=[None]*len(mats); nupd=0
    rec={k:[] for k in ["step","ema","same","pair","clean","rawpair"]}
    for t in range(STEPS):
        s=sched(t)
        if t%LOG==0 and nupd>0 and t>=FROM:
            extra=[grads(model,mats,*R.get_batch("train",gx)) for _ in range(K)]
        x,y=R.get_batch("train",g)
        Gs=grads(model,mats,x,y)
        if t%LOG==0 and nupd>0 and t>=FROM:
            row={k:[] for k in ["ema","same","pair","clean","rawpair"]}
            corr=1-B_EMA**nupd
            for j,G in enumerate(Gs):
                Pg=polar(G); Pe=inv_sqrt(S[j]/corr)
                Ss=sum(e[j]@e[j].T for e in extra)/K
                Gb=sum(e[j] for e in extra)/K
                row["ema"].append(cos(Pe@G,Pg)); row["same"].append(cos(inv_sqrt(Ss)@G,Pg))
                row["pair"].append(cos(polar(extra[0][j]),polar(extra[1][j])))
                row["clean"].append(cos(Pe@Gb,polar(Gb))); row["rawpair"].append(cos(extra[0][j],extra[1][j]))
            rec["step"].append(t)
            for k in row: rec[k].append(row[k])
        for j,G in enumerate(Gs):
            GG=G@G.T; S[j]=(1-B_EMA)*GG if S[j] is None else B_EMA*S[j]+(1-B_EMA)*GG
        nupd+=1
        # restore training grads (Gs were computed last, so p.grad holds the training minibatch gradient)
        with torch.no_grad():
            for p,buf in zip(mats,bufs):
                buf.mul_(R.BETA).add_(p.grad,alpha=1-R.BETA); p.sub_(0.02*s*R.ns5(buf))
        for grp in adam.param_groups: grp["lr"]=R.LR_ADAMW*s
        adam.step()
    summ={k:float(np.mean(rec[k])) for k in ["ema","same","pair","clean","rawpair"]}
    return {"batch":batch,"seed":seed,"val_loss":R.val_loss(model),"summary":summ,"log":rec}
if __name__=="__main__":
    import multiprocessing as mp
    pairs=[(b,s) for b in [8,32,128] for s in [0,1,2]]
    t0=time.time()
    with mp.get_context("spawn").Pool(9) as pool: recs=pool.starmap(run,pairs,chunksize=1)
    tab={}
    for b in [8,32,128]:
        rs=[r for r in recs if r["batch"]==b]
        tab[str(b)]={k:{"mean":float(np.mean([r["summary"][k] for r in rs])),"std":float(np.std([r["summary"][k] for r in rs],ddof=1))} for k in rs[0]["summary"]}
        tab[str(b)]["val_loss"]=[r["val_loss"] for r in rs]
    out={"protocol":{"K":K,"log_every":LOG,"from_step":FROM,"ema_beta":B_EMA,"steps":STEPS,"note":__doc__},"table":tab,"runs":recs}
    json.dump(out,open(OUT,"w"))
    print(f"{time.time()-t0:.0f}s"); print(json.dumps(tab,indent=1))
