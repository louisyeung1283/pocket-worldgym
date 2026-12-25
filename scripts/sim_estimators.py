"""Simulation study: how many real rollouts does a learned world model (WM) save when *ranking* policies?"""

import os
import sys
import time

import numpy as np
from scipy.stats import norm, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
R = 300 if QUICK else 1000
N = 500
MU = np.array([0.20, 0.30, 0.38, 0.45, 0.50, 0.55, 0.62, 0.70, 0.75, 0.80])
P = len(MU)
SIGMA = 0.45
W, V = 0.5, 0.3
KS = [5, 10, 20, 50, 100]
KDENSE = [2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 63, 80, 100, 125, 160, 200, 250, 320, 400, 500]
IU = np.triu_indices(P, 1)
OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def gen(rng, R, rho, bias_sd, scen="faithful", w=W, v=V, mu=MU, sigma=SIGMA, n=N):
    Pn = len(mu)
    a = rng.standard_normal((R, n, 1))
    e = rng.standard_normal((R, n, Pn))
    z = np.sqrt(w) * a + np.sqrt(1 - w) * e
    y = mu + sigma * z
    b = bias_sd * rng.standard_normal((R, 1, Pn))
    if scen == "faithful":
        c = rng.standard_normal((R, n, 1))
        nn = rng.standard_normal((R, n, Pn))
        gl = rho * z + np.sqrt(1 - rho**2) * (np.sqrt(v) * c + np.sqrt(1 - v) * nn)
    elif scen == "difficulty":
        assert rho**2 <= w
        nn = rng.standard_normal((R, n, Pn))
        gl = (rho / np.sqrt(w)) * a + np.sqrt(1 - rho**2 / w) * nn
    else:
        raise ValueError(scen)
    g = mu + b + sigma * gl
    return y, g


def theory_rho_delta(rho, scen="faithful", w=W, v=V):
    if scen == "difficulty":
        return 0.0
    vy = 2 * (1 - w)
    cov = 2 * rho * (1 - w)
    vg = 2 * (rho**2 * (1 - w) + (1 - rho**2) * (1 - v))
    return cov / np.sqrt(vy * vg)


def draw_L(rng, R, k, n=N):
    return np.argsort(rng.random((R, n)), axis=1)[:, :k]


def take(x, idx):
    return np.take_along_axis(x, idx[:, :, None], axis=1)


def lam_per_policy(yL, gL):
    yc = yL - yL.mean(1, keepdims=True)
    gc = gL - gL.mean(1, keepdims=True)
    return (yc * gc).sum(1) / np.maximum((gc * gc).sum(1), 1e-12)


def lam_shared_level(yL, gL):
    yc = yL - yL.mean(1, keepdims=True)
    gc = gL - gL.mean(1, keepdims=True)
    return ((yc * gc).sum((1, 2)) / np.maximum((gc * gc).sum((1, 2)), 1e-12))[:, None]


def lam_shared_rank(yL, gL):
    def cen(x):
        return x - x.mean(1, keepdims=True) - x.mean(2, keepdims=True) + x.mean((1, 2), keepdims=True)

    yc, gc = cen(yL), cen(gL)
    return ((yc * gc).sum((1, 2)) / np.maximum((gc * gc).sum((1, 2)), 1e-12))[:, None]


def cv_est(yL, gL, gU, lam):
    return yL.mean(1) - lam * (gL.mean(1) - gU)


def crossfit(yL, gL, gU, lamfn):
    k = yL.shape[1]
    h = k // 2
    A, B = slice(0, h), slice(h, k)
    lA = lamfn(yL[:, A], gL[:, A])
    lB = lamfn(yL[:, B], gL[:, B])
    eA = cv_est(yL[:, A], gL[:, A], gU, lB)
    eB = cv_est(yL[:, B], gL[:, B], gU, lA)
    return (h * eA + (k - h) * eB) / k


def metrics(est, gt, sig):
    re = rankdata(est, axis=1)
    rg = rankdata(gt, axis=1)
    re = re - re.mean(1, keepdims=True)
    rg = rg - rg.mean(1, keepdims=True)
    sp = (re * rg).sum(1) / np.sqrt((re**2).sum(1) * (rg**2).sum(1) + 1e-300)
    de = est[:, IU[0]] - est[:, IU[1]]
    dg = gt[:, IU[0]] - gt[:, IU[1]]
    corr = (np.sign(de) == np.sign(dg)).astype(float) + 0.5 * (de == 0)
    acc = (corr * sig).sum(1) / np.maximum(sig.sum(1), 1)
    reg = gt.max(1) - gt[np.arange(len(gt)), est.argmax(1)]
    return sp, acc, reg


def sig_pairs(y):
    d = y[:, :, IU[0]] - y[:, :, IU[1]]
    t = d.mean(1) / (d.std(1, ddof=1) / np.sqrt(y.shape[1]) + 1e-12)
    return np.abs(t) > 1.96


def diff_mse(est, gt):
    de = est[:, IU[0]] - est[:, IU[1]]
    dg = gt[:, IU[0]] - gt[:, IU[1]]
    return ((de - dg) ** 2).mean()


def k_equiv(acc_k, kgrid, accgrid):
    accm = np.maximum.accumulate(accgrid)
    if acc_k <= accm[0]:
        return kgrid[0]
    if acc_k >= accm[-1]:
        return np.inf
    j = np.searchsorted(accm, acc_k)
    x0, x1 = np.log(kgrid[j - 1]), np.log(kgrid[j])
    y0, y1 = accm[j - 1], accm[j]
    t = 0 if y1 == y0 else (acc_k - y0) / (y1 - y0)
    return float(np.exp(x0 + t * (x1 - x0)))


def run_grid(rng, rho, bias_sd, scen="faithful", label=""):
    y, g = gen(rng, R, rho, bias_sd, scen)
    gt = y.mean(1)
    gU = g.mean(1)
    sig = sig_pairs(y)
    res = {}
    for k in KDENSE:
        L = draw_L(rng, R, k)
        yL = take(y, L)
        res[("real", k)] = metrics(yL.mean(1), gt, sig) + (diff_mse(yL.mean(1), gt),)
    res[("wm", 0)] = metrics(gU, gt, sig) + (diff_mse(gU, gt),)
    lam_or = rho if scen == "faithful" else 0.0
    rd = theory_rho_delta(rho, scen)
    if scen == "faithful":
        lam_rank_or = rho * (1 - W) / (rho**2 * (1 - W) + (1 - rho**2) * (1 - V))
    else:
        lam_rank_or = 0.0
    for k in KS:
        L = draw_L(rng, R, k)
        yL, gL = take(y, L), take(g, L)
        ests = {
            "ppi_l1": cv_est(yL, gL, gU, 1.0),
            "cv_orac_level": cv_est(yL, gL, gU, lam_or),
            "cv_orac_rank": cv_est(yL, gL, gU, lam_rank_or),
            "cv_pp_insample": cv_est(yL, gL, gU, lam_per_policy(yL, gL)),
            "cv_pp_crossfit": crossfit(yL, gL, gU, lam_per_policy),
            "cv_shared_level": cv_est(yL, gL, gU, lam_shared_level(yL, gL)),
            "cv_shared_rank": cv_est(yL, gL, gU, lam_shared_rank(yL, gL)),
            "cv_shared_rank_xf": crossfit(yL, gL, gU, lam_shared_rank),
        }
        for nm, e in ests.items():
            res[(nm, k)] = metrics(e, gt, sig) + (diff_mse(e, gt),)
    return res, rd, sig.mean()


def summarize(res, rho, rd, label):
    kgrid = np.array(KDENSE, float)
    accgrid = np.array([res[("real", k)][1].mean() for k in KDENSE])
    log(f"\n=== {label}: rho_s={rho}, rho_delta(theory)={rd:.3f} ===")
    log(
        f"WM-only: spearman={res[('wm', 0)][0].mean():.3f} pairacc={res[('wm', 0)][1].mean():.3f} regret={res[('wm', 0)][2].mean():.4f}"
    )
    log(
        f"{'method':20s} {'k':>4s} {'spear':>6s} {'pacc':>6s} {'regret':>7s} {'diffMSE':>9s} {'MSEratio':>8s} {'thMSEr':>7s} {'k_eq(acc)':>9s} {'save':>6s} {'th_save':>7s}"
    )
    for nm in [
        "real",
        "ppi_l1",
        "cv_orac_level",
        "cv_orac_rank",
        "cv_pp_insample",
        "cv_pp_crossfit",
        "cv_shared_level",
        "cv_shared_rank",
        "cv_shared_rank_xf",
    ]:
        for k in KS:
            sp, acc, reg, mse = res[(nm, k)]
            msr = res[("real", k)][3] / mse
            ke = k_equiv(acc.mean(), kgrid, accgrid)
            f = k / N
            th_msr = 1 / (1 - rd**2)
            th_save = 1 / (1 - (1 - f) * rd**2)
            log(
                f"{nm:20s} {k:4d} {sp.mean():6.3f} {acc.mean():6.3f} {reg.mean():7.4f} {mse:9.2e} {msr:8.2f} {th_msr:7.2f} {ke:9.1f} {ke / k:6.2f} {th_save:7.2f}"
            )
    return accgrid


def exp_level(rng):
    log("\n##### E1: level estimation variance (single policy, finite-pop target = mean over N seeds)")
    log(
        f"{'rho':>5s} {'k':>4s} {'Var real':>10s} {'th':>10s} {'Var cv*':>10s} {'th':>10s} {'Var ppi1':>10s} {'th':>10s} {'ratio':>6s} {'1/(1-r2)':>8s}"
    )
    for rho in [0.3, 0.6, 0.9]:
        y, g = gen(rng, 4000, rho, 0.0, mu=np.array([0.5]))
        gt = y.mean(1)[:, 0]
        gU = g.mean(1)
        for k in [5, 20, 100]:
            L = draw_L(rng, 4000, k)
            yL, gL = take(y, L), take(g, L)
            r = yL.mean(1)[:, 0] - gt
            c = cv_est(yL, gL, gU, rho)[:, 0] - gt
            p1 = cv_est(yL, gL, gU, 1.0)[:, 0] - gt
            fpc = (N - k) / (N - 1) / k
            s2 = SIGMA**2
            th_r = s2 * fpc
            th_c = s2 * (1 - rho**2) * fpc
            th_p = s2 * 2 * (1 - rho) * fpc
            log(
                f"{rho:5.2f} {k:4d} {r.var():10.3e} {th_r:10.3e} {c.var():10.3e} {th_c:10.3e} {p1.var():10.3e} {th_p:10.3e} {r.var() / c.var():6.2f} {1 / (1 - rho**2):8.2f}"
            )
    log("Superpopulation target (true mu=0.5), optimal lambda:")
    for rho in [0.6, 0.9, 0.95]:
        y, g = gen(rng, 4000, rho, 0.0, mu=np.array([0.5]))
        gU = g.mean(1)
        for k in [20, 100, 250]:
            L = draw_L(rng, 4000, k)
            yL, gL = take(y, L), take(g, L)
            r = yL.mean(1)[:, 0] - 0.5
            c = cv_est(yL, gL, gU, rho)[:, 0] - 0.5
            f = k / N
            log(
                f"  rho={rho} k={k}: Var ratio real/cv = {r.var() / c.var():.2f}  theory 1/(1-(1-f)rho^2) = {1 / (1 - (1 - f) * rho**2):.2f}"
            )


def exp_crn(rng):
    log("\n##### E4: CRN-paired vs independent seeds, real-only (pairwise accuracy / diff-MSE)")
    y, g = gen(rng, R, 0.8, 0.0)
    gt = y.mean(1)
    sig = sig_pairs(y)
    for k in [10, 20, 50, 100]:
        L = draw_L(rng, R, k)
        ep = take(y, L).mean(1)
        Li = np.argsort(rng.random((R, N, P)), axis=1)[:, :k, :]
        ei = np.take_along_axis(y, Li, axis=1).mean(1)
        mp, mi = diff_mse(ep, gt), diff_mse(ei, gt)
        log(
            f"k={k:3d}: paired acc={metrics(ep, gt, sig)[1].mean():.3f} indep acc={metrics(ei, gt, sig)[1].mean():.3f} diffMSE ratio indep/paired={mi / mp:.2f} (theory 1/(1-w)={1 / (1 - W):.2f})"
        )
    lam = 0.8
    for k in [10, 20, 50]:
        L = draw_L(rng, R, k)
        eh = cv_est(take(y, L), take(g, L), g.mean(1), lam)
        Li = np.argsort(rng.random((R, N, P)), axis=1)[:, :k, :]
        yLi, gLi = np.take_along_axis(y, Li, 1), np.take_along_axis(g, Li, 1)
        ehi = cv_est(yLi, gLi, g.mean(1), lam)
        log(
            f"hybrid(lam=0.8) k={k:3d}: shared-L acc={metrics(eh, gt, sig)[1].mean():.3f} indep-L acc={metrics(ehi, gt, sig)[1].mean():.3f} diffMSE ratio={diff_mse(ehi, gt) / diff_mse(eh, gt):.2f}"
        )


def exp_binary(rng):
    log(
        "\n##### E6: binary success vs continuous coverage (latent u = m_i + z, success = u > 1.2816, coverage = Phi(u))"
    )
    p = MU
    m = 1.2816 + norm.ppf(p)
    true_order = m
    Rb = R
    for rho in [0.8, 0.9, 0.95]:
        a = rng.standard_normal((Rb, N, 1))
        e = rng.standard_normal((Rb, N, P))
        z = np.sqrt(W) * a + np.sqrt(1 - W) * e
        c = rng.standard_normal((Rb, N, 1))
        nn = rng.standard_normal((Rb, N, P))
        zt = rho * z + np.sqrt(1 - rho**2) * (np.sqrt(V) * c + np.sqrt(1 - V) * nn)
        u, ut = m + z, m + zt
        ys, gs = (u > 1.2816).astype(float), (ut > 1.2816).astype(float)
        yc, gc = norm.cdf(u), norm.cdf(ut)
        rs_bin = np.corrcoef(ys[..., 4].ravel(), gs[..., 4].ravel())[0, 1]
        rs_cov = np.corrcoef(yc[..., 4].ravel(), gc[..., 4].ravel())[0, 1]
        rs_mix = np.corrcoef(ys[..., 4].ravel(), gc[..., 4].ravel())[0, 1]
        dyb = (ys[..., 4] - ys[..., 5]).ravel()
        dgb = (gs[..., 4] - gs[..., 5]).ravel()
        dgc = (gc[..., 4] - gc[..., 5]).ravel()
        dyc = (yc[..., 4] - yc[..., 5]).ravel()
        log(
            f"latent rho={rho}: per-seed corr success/success={rs_bin:.3f} (theory (2/pi)asin(r)={2 / np.pi * np.arcsin(rho):.3f} at median), coverage/coverage={rs_cov:.3f}, success/imag-coverage={rs_mix:.3f}"
        )
        log(
            f"   rho_delta: succ/succ={np.corrcoef(dyb, dgb)[0, 1]:.3f} succ/imagcov={np.corrcoef(dyb, dgc)[0, 1]:.3f} cov/cov={np.corrcoef(dyc, dgc)[0, 1]:.3f}"
        )
        true = np.broadcast_to(true_order, (Rb, P))
        allp = np.ones((Rb, len(IU[0])), bool)
        rows = []
        for k in [10, 20, 50, 100]:
            L = draw_L(rng, Rb, k)
            out = []
            for yy, gg in [(ys, gs), (ys, gc), (yc, gc)]:
                yL, gL = take(yy, L), take(gg, L)
                er = yL.mean(1)
                eh = cv_est(yL, gL, gg.mean(1), lam_shared_rank(yL, gL))
                out += [metrics(er, true, allp)[1].mean(), metrics(eh, true, allp)[1].mean()]
            rows.append((k, out))
        for k, o in rows:
            log(
                f"   k={k:3d} pairacc vs true order: real-succ={o[0]:.3f} hyb(succ,imag-succ)={o[1]:.3f} hyb(succ,imag-cov)={o[3]:.3f} | real-cov={o[4]:.3f} hyb(cov,imag-cov)={o[5]:.3f}"
            )
    a = rng.standard_normal((Rb, N, 1))
    e = rng.standard_normal((Rb, N, P))
    z = np.sqrt(W) * a + np.sqrt(1 - W) * e
    u = m + z
    ys, yc = (u > 1.2816).astype(float), norm.cdf(u)
    true = np.broadcast_to(true_order, (Rb, P))
    allp = np.ones((Rb, len(IU[0])), bool)
    accs, accc = [], []
    for k in KDENSE[:-3]:
        L = draw_L(rng, Rb, k)
        accs.append(metrics(take(ys, L).mean(1), true, allp)[1].mean())
        accc.append(metrics(take(yc, L).mean(1), true, allp)[1].mean())
    kg = np.array(KDENSE[:-3], float)
    for k in [10, 20, 50]:
        i = KDENSE.index(k)
        log(
            f"   coverage at k={k}: acc={accc[i]:.3f}; success needs k~{k_equiv(accc[i], kg, np.array(accs)):.0f} for the same accuracy"
        )


def exp_bias(rng):
    log("\n##### E3: WM-only is bias-limited; hybrid is not (rho_s=0.9)")
    for bs in [0.0, 0.02, 0.05, 0.1, 0.2]:
        y, g = gen(rng, R, 0.9, bs)
        gt = y.mean(1)
        sig = sig_pairs(y)
        wm = metrics(g.mean(1), gt, sig)
        L = draw_L(rng, R, 20)
        yL, gL = take(y, L), take(g, L)
        h = metrics(cv_est(yL, gL, g.mean(1), lam_shared_rank(yL, gL)), gt, sig)
        r = metrics(yL.mean(1), gt, sig)
        bias_h = (cv_est(yL, gL, g.mean(1), lam_shared_rank(yL, gL)) - gt).mean()
        log(
            f"bias_sd={bs:.2f}: WM-only spear={wm[0].mean():.3f} pacc={wm[1].mean():.3f} regret={wm[2].mean():.4f} | hybrid k=20 spear={h[0].mean():.3f} pacc={h[1].mean():.3f} (mean err {bias_h:+.4f}) | real k=20 pacc={r[1].mean():.3f}"
        )
    log(
        "WM-only with N->inf seeds: error floor = |b_i-b_j| vs gaps; P(pair flip) = Phi(-|gap|/(sqrt2*bias_sd)) per pair"
    )


def exp_stratified(rng):
    log("\n##### E5b: stratified seed sampling on the cross-policy WM mean gbar(s) (k strata, 1 seed each)")
    for rho in [0.6, 0.9]:
        y, g = gen(rng, R, rho, 0.05)
        gt = y.mean(1)
        sig = sig_pairs(y)
        gU = g.mean(1)
        gbar = g.mean(2)
        order = np.argsort(gbar, axis=1)
        for k in [10, 20, 50]:
            L = draw_L(rng, R, k)
            edges = np.linspace(0, N, k + 1).astype(int)
            pick = np.stack([order[np.arange(R), rng.integers(edges[j], edges[j + 1], R)] for j in range(k)], 1)
            out = []
            for LL in (L, pick):
                yL, gL = take(y, LL), take(g, LL)
                er = yL.mean(1)
                eh = cv_est(yL, gL, gU, lam_shared_rank(yL, gL))
                out.append(
                    (
                        diff_mse(er, gt),
                        metrics(er, gt, sig)[1].mean(),
                        diff_mse(eh, gt),
                        metrics(eh, gt, sig)[1].mean(),
                        ((er[:, 0] - gt[:, 0]) ** 2).mean(),
                    )
                )
            (ms, as_, mhs, ahs, lvs), (mt, at, mht, aht, lvt) = out
            log(
                f"rho={rho} k={k:3d}: real SRS acc={as_:.3f} strat acc={at:.3f} (diffMSE ratio {ms / mt:.2f}, LEVEL MSE ratio {lvs / lvt:.2f}) | hybrid SRS acc={ahs:.3f} strat acc={aht:.3f} (diffMSE ratio {mhs / mht:.2f})"
            )


def exp_adaptive(rng):
    log("\n##### E5a: adaptive allocation (racing on adjacent pairs), equal total real budget P*k")
    Ra = 300 if QUICK else 600
    MU_SPREAD = np.array([0.05, 0.10, 0.20, 0.45, 0.50, 0.55, 0.80, 0.90, 0.93, 0.95])
    for mset, rho in [("tight", 0.0), ("tight", 0.8), ("spread", 0.0), ("spread", 0.8)]:
        mu_ = MU if mset == "tight" else MU_SPREAD
        y, g = gen(rng, Ra, max(rho, 1e-9), 0.05, mu=mu_)
        gt = y.mean(1)
        sig = sig_pairs(y)
        gU = g.mean(1)
        for k in [10, 20, 50]:
            B = P * k
            est = {"uniform": np.zeros((Ra, P)), "race_pairs": np.zeros((Ra, P)), "elim_top1": np.zeros((Ra, P))}
            for r in range(Ra):
                perm = rng.permutation(N)
                yr, gr = y[r][perm], g[r][perm]

                def lam_of(nmin):
                    if rho == 0:
                        return 0.0
                    return float(lam_shared_rank(yr[None, :nmin], gr[None, :nmin])[0, 0])

                lu = lam_of(k)
                est["uniform"][r] = yr[:k].mean(0) - lu * (gr[:k].mean(0) - gU[r])
                for rule in ("race_pairs", "elim_top1"):
                    n = np.full(P, max(3, k // 2))
                    spent = n.sum()
                    step = max(1, k // 10)
                    while True:
                        lam_a = lam_of(n.min())
                        d = yr - lam_a * gr
                        th = np.array([d[: n[i], i].mean() for i in range(P)]) + lam_a * gU[r]

                        def z(a_, b_):
                            m_ = min(n[a_], n[b_])
                            dd = d[:m_, a_] - d[:m_, b_]
                            return abs(th[a_] - th[b_]) / (dd.std(ddof=1) / np.sqrt(m_) + 1e-9)

                        if rule == "race_pairs":
                            o = np.argsort(th)
                            amb = set()
                            for a_, b_ in zip(o[:-1], o[1:]):
                                if z(a_, b_) < 2.0:
                                    amb.update([a_, b_])
                            amb = sorted(amb) if amb else list(range(P))
                        else:
                            best = int(np.argmax(th))
                            amb = [i for i in range(P) if i == best or z(i, best) < 2.0]
                            if len(amb) == 1:
                                break
                        cost = step * len(amb)
                        if spent + cost > B:
                            break
                        n[amb] += step
                        spent += cost
                    est[rule][r] = th
            m = {kk: metrics(v, gt, sig) for kk, v in est.items()}
            top1 = {kk: (v.argmax(1) == gt.argmax(1)).mean() for kk, v in est.items()}
            log(
                f"{mset} rho_s={rho} k={k:3d} (budget {B}): "
                + " | ".join(
                    f"{kk}: pacc={m[kk][1].mean():.3f} spear={m[kk][0].mean():.3f} regret={m[kk][2].mean():.4f} top1={top1[kk]:.3f}"
                    for kk in est
                )
            )
    for nm, mu_ in [("tight", MU), ("spread", MU_SPREAD)]:
        gaps = np.diff(np.sort(mu_))
        H = np.sum(1 / np.r_[gaps[0], np.minimum(gaps[:-1], gaps[1:]), gaps[-1]] ** 2)
        log(
            f"{nm}: full-ranking hardness: uniform needs P/min_gap^2 = {P / gaps.min() ** 2:.0f}, gap-adaptive needs sum_i 1/gap_i^2 = {H:.0f} -> ideal gain {P / gaps.min() ** 2 / H:.2f}x"
        )


def exp_bootstrap(rng):
    log("\n##### E7: bootstrap CI coverage for expected ranking metrics at k=20 (hybrid, rho_s=0.8)")
    k, M, Bb, Rout = 20, (50 if QUICK else 200), 200, (40 if QUICK else 100)
    rho = 0.8

    def evalpop(y, g, rng, M):
        gt = y.mean(1)
        sig = sig_pairs(y)
        gU = g.mean(1)
        R_ = y.shape[0]
        sp_acc = np.zeros((R_, 2))
        for _ in range(M):
            L = draw_L(rng, R_, k, n=y.shape[1])
            yL, gL = take(y, L), take(g, L)
            m = metrics(cv_est(yL, gL, gU, lam_shared_rank(yL, gL)), gt, sig)
            sp_acc += np.c_[m[0], m[1]] / M
        return sp_acc

    vals = []
    for _ in range(10):
        y, g = gen(rng, 200, rho, 0.05)
        vals.append(evalpop(y, g, rng, M))
    vals = np.concatenate(vals)
    truth = vals.mean(0)
    log(
        f"sd across seed-populations of E_L[metric | population] (incl. MC noise of M={M}): {vals.std(0)}  -> ideal 95% CI width ~ {3.92 * vals.std(0)}"
    )
    cov = {"cluster": np.zeros(2), "naive": np.zeros(2)}
    widths = {"cluster": np.zeros(2), "naive": np.zeros(2)}
    for _ in range(Rout):
        y, g = gen(rng, 1, rho, 0.05)
        for kind in ("cluster", "naive"):
            if kind == "cluster":
                idx = rng.integers(0, N, (Bb, N))
                yb = y[0][idx]
                gb = g[0][idx]
            else:
                idx = rng.integers(0, N, (Bb, N, P))
                yb = np.take_along_axis(np.broadcast_to(y[0], (Bb, N, P)), idx, 1)
                gb = np.take_along_axis(np.broadcast_to(g[0], (Bb, N, P)), idx, 1)
            st = evalpop(yb, gb, rng, M)
            lo, hi = np.percentile(st, 2.5, 0), np.percentile(st, 97.5, 0)
            cov[kind] += (lo <= truth) & (truth <= hi)
            widths[kind] += hi - lo
    for kind in cov:
        log(
            f"{kind:8s}: coverage (spearman, pairacc) = {cov[kind] / Rout}, mean width = {widths[kind] / Rout}   [truth={truth}]"
        )


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261216)
    log(f"R={R} replicates, N={N}, P={P}, mu={MU.tolist()}, sigma={SIGMA}, w={W}, v={V}")
    exp_level(rng)
    log("\n##### E2: ranking grid (faithful WM, bias_sd=0.05)")
    for rho in [0.3, 0.6, 0.8, 0.9, 0.95]:
        res, rd, fs = run_grid(rng, rho, 0.05)
        summarize(res, rho, rd, f"faithful bias0.05 (frac sig pairs {fs:.2f})")
    log("\n##### E2b: difficulty-only WM (captures seed difficulty, nothing policy-specific)")
    res, rd, fs = run_grid(rng, 0.6, 0.05, scen="difficulty")
    summarize(res, 0.6, rd, "difficulty-only")
    exp_bias(rng)
    exp_crn(rng)
    exp_binary(rng)
    exp_stratified(rng)
    exp_adaptive(rng)
    exp_bootstrap(rng)
    log(f"\nTotal time {time.time() - t0:.0f}s")
    out_dir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sim_estimators_quick.txt" if QUICK else "sim_estimators.txt"), "w") as f:
        f.write("\n".join(OUT))


if __name__ == "__main__":
    main()
