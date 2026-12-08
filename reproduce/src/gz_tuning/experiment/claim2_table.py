# src/gz_tuning/experiment/claim2_table.py
"""Claim 2 analysis (pre-registered, see claim2_spec.json): joint filter vs two independent single-DQD filters, coupling sweep, paired seeds.
Per level and n in (5, 20, 40, 120), reachable truths: success / median margin under BOTH decision rules (plug-in at the point estimate; Bayes decision under the belief), shared-parameter nRMSE (E_c1, E_c2, alpha1, alpha2),
90% marginal coverage of those four parameters; paired exact McNemar on success, Wilcoxon + cluster-bootstrap CI on the median log2 margin ratio (decoupled / joint).
Pre-registered predictions: (P1) at C_cross=0 the arms are equivalent: paired success-difference CI within +-0.10 AND median log2 margin ratio CI within +-0.5 (n=40 and n=120);
(P2) the joint advantage grows with C_cross: pooled Spearman correlation between level and per-seed log2 margin ratio is > 0 (one-sided cluster bootstrap over seeds, p<0.05).
usage: python claim2_table.py <dir> <dec_arm dec|dec_bg> <levels e.g. 0,0.05,0.12>"""
import glob, json, sys
from types import SimpleNamespace as NS
import numpy as np
from scipy.stats import binomtest, wilcoxon, spearmanr
import task_success as TS
from kalman import vector_to_params
d, decarm, levels = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(",")]; NSN = (5, 20, 40, 120)
rng = np.random.default_rng(0); SD4 = np.array([0.5895, 0.5816, 0.0283, 0.028]); VMAX = 1.5 / 0.06
def belief(th): return NS(particles=[NS(weight=1.0 / len(th), kalman=NS(params=vector_to_params(np.asarray(t, float), E_cm_intra1=0.3, E_cm_intra2=0.3))) for t in th])
def plugin(truth, th, n):
    try: return TS.evaluate_task(belief([th]), vector_to_params(np.asarray(truth, float), E_cm_intra1=0.3, E_cm_intra2=0.3), T=100.0, vg_max=VMAX, rng=np.random.default_rng(777_000 + n))
    except Exception: return {"success": False, "margin": float("nan")}
def load(level):
    J = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/joint_L{level:g}/claim1_samp_utB_seed*.json")}
    D = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/c2_{decarm}_L{level:g}_seed*.json") if not f.endswith(".skip")}
    D = {s: v for s, v in D.items() if v}; crashed = []
    for f in glob.glob(f"{d}/c2_{decarm}_L{level:g}_seed*.json.skip"):                       # a decoupled run that crashed on a truth the joint filter handled counts as a FAILED recommendation, never as a dropped seed
        s = int(f.split("seed")[1].split(".")[0])
        if s in J:
            nan = float("nan"); D[s] = {"reachable": J[s]["task_ref"]["reachable"], "seconds": nan, "crashed": True, "snaps": [{"n": n, "plugin": {"success": False, "margin": nan}, "bayes": {"success": False, "margin": nan}, "nrmse4": nan, "pit4": [nan] * 4} for n in NSN]}; crashed.append(s)
    seeds = sorted(s for s in J if s in D and D[s]["reachable"]); print(f"   decoupled runs that crashed and are counted as failures: {len(crashed)} {sorted(crashed)}"); return J, D, seeds
def jsnap(r, n): return next(x for x in r["arms"]["active"] if x["n"] == n)
def dsnap(r, n): return next(x for x in r["snaps"] if x["n"] == n)
def rows(level, n, J, D, seeds):
    out = {"joint_plug": [], "joint_bayes": [], "dec_plug": [], "dec_bayes": [], "nr_j": [], "nr_d": [], "cov_j": [], "cov_d": []}
    for s in seeds:
        j, dd = jsnap(J[s], n), dsnap(D[s], n); tr = np.array(J[s]["truth"]); mu = tr + np.array(j["err"])
        out["joint_plug"].append(plugin(tr, mu, n)); out["joint_bayes"].append(j["task"]); out["dec_plug"].append(dd["plugin"]); out["dec_bayes"].append(dd["bayes"])
        out["nr_j"].append(float(np.sqrt(np.mean((np.array(j["err"])[:4] / SD4) ** 2)))); out["nr_d"].append(dd["nrmse4"])
        out["cov_j"].append(np.mean([(0.05 <= p <= 0.95) for p in j["pit"][:4]])); out["cov_d"].append(np.mean([(0.05 <= p <= 0.95) for p in dd["pit4"]]))
    return out
def ok(t): return np.array([float(x.get("success", False)) for x in t]); 
def mg(t): return np.array([x.get("margin", np.nan) for x in t], float)
def lr(a, b): return np.log2(np.maximum(mg(a), 1e-3) / np.maximum(mg(b), 1e-3))
def cboot(v, f, B=3000): v = np.asarray(v, float); b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]; return f(v), np.nanpercentile(b, [2.5, 97.5])
pool = []                                                                  # (level, seed, log2 margin ratio at n=120, plug-in)
for L in levels:
    J, D, seeds = load(L); print(f"\n=== C_cross = {L:g}: {len(seeds)} paired reachable seeds (joint {len(J)}, decoupled {len(D)}) ===")
    if not seeds: continue
    for n in NSN:
        r = rows(L, n, J, D, seeds); print(f" n={n}")
        for rule in ("plug", "bayes"):
            a, b = r[f"joint_{rule}"], r[f"dec_{rule}"]; oa, ob = ok(a), ok(b); fw, bw = int(((oa == 1) & (ob == 0)).sum()), int(((oa == 0) & (ob == 1)).sum()); pm = binomtest(fw, fw + bw, .5).pvalue if fw + bw else 1.0
            x = lr(b, a); x = x[np.isfinite(x)]; pw = wilcoxon(x).pvalue if np.any(x != 0) else 1.0; md, ci = cboot(x, np.median); dm, dci = cboot(oa - ob, np.mean)
            print(f"   {rule:5s} success joint {oa.mean():.2f} dec {ob.mean():.2f} (joint-dec diff {dm:+.2f} [{dci[0]:+.2f},{dci[1]:+.2f}], discordant {fw}-{bw}, McNemar p={pm:.3f}) | median margin joint {np.nanmedian(mg(a)):.2f} dec {np.nanmedian(mg(b)):.2f}, median log2(dec/joint) {md:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] Wilcoxon p={pw:.3f}")
        print(f"   shared-parameter nRMSE joint {np.nanmean(r['nr_j']):.3f} dec {np.nanmean(r['nr_d']):.3f} | 90% coverage joint {np.nanmean(r['cov_j']):.2f} dec {np.nanmean(r['cov_d']):.2f}")
        if n == 120:
            for s, v in zip(seeds, lr(r["dec_plug"], r["joint_plug"])): pool.append((L, s, v))
    print("   decoupled wall-clock per seed (two filters):", f"{np.nanmean([D[s]['seconds'] for s in seeds]):.0f}s")
    if L == levels[0] and L == 0.0:
        for n in (40, 120):
            r = rows(L, n, J, D, seeds); oa, ob = ok(r["joint_plug"]), ok(r["dec_plug"]); dm, dci = cboot(oa - ob, np.mean); x = lr(r["dec_plug"], r["joint_plug"]); x = x[np.isfinite(x)]; md, ci = cboot(x, np.median)
            print(f"   P1 at n={n}: success-difference CI [{dci[0]:+.2f},{dci[1]:+.2f}] within +-0.10: {dci[0] > -0.10 and dci[1] < 0.10}; log2 margin ratio CI [{ci[0]:+.2f},{ci[1]:+.2f}] within +-0.5: {ci[0] > -0.5 and ci[1] < 0.5}")
if len(set(p[0] for p in pool)) > 1:
    P = np.array([(p[0], p[1], p[2]) for p in pool if np.isfinite(p[2])]); rho = spearmanr(P[:, 0], P[:, 2]).correlation; sd = sorted(set(P[:, 1])); bs = []
    for _ in range(2000):
        pick = rng.choice(sd, len(sd)); Q = np.vstack([P[P[:, 1] == s] for s in pick]); bs.append(spearmanr(Q[:, 0], Q[:, 2]).correlation)
    print(f"\nP2 (n=120, plug-in): pooled Spearman(level, log2 margin ratio dec/joint) = {rho:+.3f}, cluster-bootstrap 95% CI [{np.nanpercentile(bs, 2.5):+.3f},{np.nanpercentile(bs, 97.5):+.3f}], one-sided p(rho<=0) = {np.mean(np.array(bs) <= 0):.3f}")
