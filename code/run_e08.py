"""E08 hypoglycaemia safety on the saved E01 predictions (no retraining). Decisions D40-D47 in DECISIONS.md.
Usage: python run_e08.py <data_dir> <E01_run_dir> <out_dir>
Outputs (aggregates only, no per-sample data):
  08_alarms.csv           every model x rule x horizon x level x lockout x threshold choice
  08_alarms_per_patient.csv   primary setting (lockout 30, budgets 0.5 / 1)
  08_primary_tests.csv    the 6 primary comparisons with Holm correction
  08_operating_curves.csv test sensitivity vs false alarms per day (exploratory)
  08_sparsification.csv, 08_ause.csv, 08_situations.csv, figures/"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.evaluate as E, uqgluc.assemble as A, uqgluc.events as EV

BUDGETS, LOCKOUTS, LEVELS = (0.5, 1.0), (30, 0, 60), (70.0, 54.0)
FIXED_P = (0.5, 0.2, 0.1)
NCAND, NBOOT, FALL = 3000, 2000, -2.0


def raise_alarms(pos, t, lock):
    """pos: sorted positions with score >= threshold; t[pos] grid indices; keep alarms at least `lock` steps apart."""
    if lock <= 1:
        return pos
    keep, last = [], -10 ** 9
    for i, ti in zip(pos.tolist(), t[pos].tolist()):
        if ti - last >= lock:
            keep.append(i); last = ti
    return np.array(keep, int)


class Series:
    """One patient x split x level x horizon: eligible origins (sorted), truth flags and episodes."""

    def __init__(self, t_elig, onsets_all, onsets_split, h, n_origins):
        self.t, self.days = t_elig, n_origins * D.DT / 1440
        lo = np.searchsorted(onsets_all, t_elig, "right"); hi = np.searchsorted(onsets_all, t_elig + h, "right")
        self.true = hi > lo                                              # an onset in (t, t+h]  (D42)
        a = np.searchsorted(t_elig, onsets_split - h, "left"); b = np.searchsorted(t_elig, onsets_split, "left")
        ok = b > a                                                       # scorable episodes
        self.onset, self.a, self.b = onsets_split[ok], a[ok], b[ok]

    def evaluate(self, score, thr, lock):
        al = raise_alarms(np.flatnonzero(score >= thr), self.t, lock)
        first = np.searchsorted(al, self.a, "left")
        det = (first < len(al))
        det[det] = al[first[det]] < self.b[det]
        warn = (self.onset[det] - self.t[al[first[det]]]) * D.DT
        n_false = int((~self.true[al]).sum())
        return int(det.sum()), len(self.onset), n_false, len(al), warn


def _selftest():
    t = np.arange(0, 20); on = np.array([10])
    s = Series(t, on, on, 6, 288)
    sc = np.zeros(20); sc[[1, 5, 6, 15]] = 1
    det, n, fa, na, warn = s.evaluate(sc, 0.5, 0)
    assert (det, n, fa, na) == (1, 1, 2, 4) and warn.tolist() == [25]       # alarms at 1 and 15 are false
    det, n, fa, na, warn = s.evaluate(sc, 0.5, 6)
    assert (det, n, fa, na) == (0, 1, 2, 2)                                 # lockout keeps 1 (false) and 15 (false)
    assert s.evaluate(np.zeros(20), 0.5, 6)[:4] == (0, 1, 0, 0)


def pool(series, scores, thr, lock):
    rows = np.array([s.evaluate(x, thr, lock)[:4] + (s.days,) for s, x in zip(series, scores)], float)
    warn = np.concatenate([s.evaluate(x, thr, lock)[4] for s, x in zip(series, scores)])
    return rows, warn                                                      # rows: det, n_ep, n_false, n_alarm, days


def candidates(scores):
    u = np.unique(np.concatenate(scores))
    return u[::-1][:NCAND]


def choose(series, scores, lock, budget):
    best = None
    cand = candidates(scores)
    if len(cand) == NCAND:                                   # check that the search was not cut off inside the budget
        r = np.array([s.evaluate(x, cand[-1], lock)[:4] + (s.days,) for s, x in zip(series, scores)], float).sum(0)
        if r[2] / r[4] <= budget:
            print("WARNING threshold search truncated", lock, budget, flush=True)
    for thr in cand:
        r = np.array([s.evaluate(x, thr, lock)[:4] + (s.days,) for s, x in zip(series, scores)], float).sum(0)
        rate, sens = r[2] / r[4], r[0] / max(r[1], 1)
        if rate <= budget and (best is None or (sens, -rate) > (best[0], -best[1])):   # strictest wins ties (descending)
            best = (sens, rate, thr)
    return best


def boot_ci(num, den, B):
    v = num[B].sum(1) / np.maximum(den[B].sum(1), 1e-12)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def signflip_p(diff):
    d = np.asarray(diff, float)
    S = np.array(list(itertools.product((-1, 1), repeat=len(d))), float)
    return float((np.abs(S @ d) >= abs(d.sum()) - 1e-9).mean())


def holm(p):
    p = np.asarray(p); order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(run, 1.0)
    return adj


def main():
    DATA, RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
    EV._selftest(); _selftest()
    S = A.load(DATA, RUN); P, idx, Y, mix, MODELS = S["P"], S["idx"], S["Y"], S["mix"], S["models"]
    assert S["has_twin"]
    PIDS = sorted(P); HZ = list(D.HORIZONS)
    SEL = {s: {q: np.flatnonzero(idx[f"{s}_pid"] == q)[np.argsort(idx[f"{s}_origin"][idx[f"{s}_pid"] == q])] for q in PIDS} for s in ("val", "test")}
    ORG = {s: {q: idx[f"{s}_origin"][SEL[s][q]].astype(int) for q in PIDS} for s in ("val", "test")}
    B = np.random.default_rng(0).integers(0, len(PIDS), (NBOOT, len(PIDS)))

    # ------------------------------------------------------------------ alarms (D40-D45)
    rows, prows, curves, keep = [], [], [], {}
    for level in LEVELS:
        epi = {q: EV.episodes(P[q].df.cgm.values.astype(float), level) for q in PIDS}
        for j, h in enumerate(HZ):
            ser, el = {}, {}
            for s in ("val", "test"):
                ser[s], el[s] = [], []
                for q in PIDS:
                    d = P[q].df; cgm = d.cgm.values.astype(float); onsets, ongoing = epi[q]
                    m = (cgm[ORG[s][q]] >= level) & ~ongoing[ORG[s][q]]
                    region = d.scored.values if s == "test" else (d.part.values == "val")
                    ser[s].append(Series(ORG[s][q][m], onsets, onsets[region[onsets]], h, len(ORG[s][q])))
                    el[s].append(SEL[s][q][m])
            jobs = []                                                    # (model, rule, {split: scores per patient})
            for n in MODELS:
                p_sc, m_sc = {}, {}
                for s in ("val", "test"):
                    w, mu, sd = (a[:, j] if a.ndim == 2 else a[:, j, :] for a in mix[(n, s)])
                    p_all = E.cdf(w, mu, sd, np.full(len(mu), level)); mean = E.moments(w, mu, sd)[0]
                    p_sc[s] = [p_all[i] for i in el[s]]; m_sc[s] = [-mean[i] for i in el[s]]
                jobs += [(n, "prob", p_sc), (n, "mean", m_sc)]
            jobs.append(("CurrentCGM", "current", {s: [-P[q].df.cgm.values.astype(float)[x.t] for q, x in zip(PIDS, ser[s])] for s in ("val", "test")}))

            for n, rule, sc in jobs:
                def record(lock_min, choice, thr, val_rate=np.nan, val_sens=np.nan):
                    r, warn = pool(ser["test"], sc["test"], thr, lock_min // D.DT)
                    tot = r.sum(0); lo, hi = boot_ci(r[:, 0], r[:, 1], B); flo, fhi = boot_ci(r[:, 2], r[:, 4], B)
                    shown = thr if rule == "prob" else -thr              # glucose threshold for mean / current rules
                    rows.append(dict(level=int(level), horizon_min=h * D.DT, model=n, rule=rule, lockout_min=lock_min, choice=choice,
                                     threshold=shown, val_sens=val_sens, val_fa_per_day=val_rate,
                                     n_episodes=int(tot[1]), detected=int(tot[0]), sensitivity=tot[0] / max(tot[1], 1), sens_lo=lo, sens_hi=hi,
                                     fa_per_day=tot[2] / tot[4], fa_lo=flo, fa_hi=fhi, n_alarms=int(tot[3]),
                                     ppv_alarm=(tot[3] - tot[2]) / tot[3] if tot[3] else np.nan,
                                     warn_median_min=float(np.median(warn)) if len(warn) else np.nan,
                                     warn_mean_min=float(warn.mean()) if len(warn) else np.nan))
                    return r

                for lock_min in LOCKOUTS:
                    for budget in BUDGETS:
                        best = choose(ser["val"], sc["val"], lock_min // D.DT, budget)
                        if best is None:
                            print("no threshold within budget", level, h, n, rule, lock_min, budget, flush=True); continue
                        r = record(lock_min, f"budget_{budget}", best[2], best[1], best[0])
                        if lock_min == 30:
                            keep[(int(level), h * D.DT, n, rule, budget)] = r
                            for q, x in zip(PIDS, r):
                                prows.append(dict(level=int(level), horizon_min=h * D.DT, model=n, rule=rule, budget=budget, pid=q,
                                                  detected=int(x[0]), n_episodes=int(x[1]), false_alarms=int(x[2]), days=x[4]))
                if rule == "prob":
                    for t in FIXED_P:
                        record(30, f"p>={t}", t)
                elif rule == "mean":
                    record(30, f"mean<{int(level)}",np.nextafter(-level, np.inf))  # score >= thr  <=>  mean < level
                cand = candidates(sc["test"])                            # exploratory operating curve on test
                for thr in cand[::max(1, len(cand) // 600)]:             # all thresholds when the score is discrete
                    tot = pool(ser["test"], sc["test"], thr, 30 // D.DT)[0].sum(0)
                    if tot[2] / tot[4] > 3:
                        break
                    curves.append(dict(level=int(level), horizon_min=h * D.DT, model=n, rule=rule,
                                       sensitivity=tot[0] / max(tot[1], 1), fa_per_day=tot[2] / tot[4]))
                print("alarms", int(level), h * D.DT, n, rule, flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "08_alarms.csv", index=False)
    pd.DataFrame(prows).to_csv(OUT / "08_alarms_per_patient.csv", index=False)
    cur = pd.DataFrame(curves); cur.to_csv(OUT / "08_operating_curves.csv", index=False)

    tests = []
    for hm in (30, 60):
        for label, a, b in (("DeepEnsemble vs UKF (prob)", ("DeepEnsemble", "prob"), ("UKF", "prob")),
                            ("DeepEnsemble: prob vs mean", ("DeepEnsemble", "prob"), ("DeepEnsemble", "mean")),
                            ("UKF: prob vs mean", ("UKF", "prob"), ("UKF", "mean"))):
            ra, rb = keep[(70, hm) + a + (1.0,)], keep[(70, hm) + b + (1.0,)]
            assert np.all(ra[:, 1] == rb[:, 1])
            den = ra[:, 1]; diff = ra[:, 0] - rb[:, 0]; lo, hi = boot_ci(diff, den, B)
            tests.append(dict(horizon_min=hm, comparison=label, n_episodes=int(den.sum()),
                              sens_a=ra[:, 0].sum() / den.sum(), sens_b=rb[:, 0].sum() / den.sum(),
                              diff=diff.sum() / den.sum(), diff_lo=lo, diff_hi=hi,
                              fa_per_day_a=ra[:, 2].sum() / ra[:, 4].sum(), fa_per_day_b=rb[:, 2].sum() / rb[:, 4].sum(),
                              p_signflip=signflip_p(diff)))
    tests = pd.DataFrame(tests); tests["p_holm"] = holm(tests.p_signflip.values)
    tests.to_csv(OUT / "08_primary_tests.csv", index=False)
    print(tests.round(3).to_string(index=False), flush=True)

    # ------------------------------------------------------------------ situations known at forecast time (D47)
    org, pid = idx["test_origin"].astype(int), idx["test_pid"]
    sit = {k: np.zeros(len(org), bool) for k in ("overnight", "after_meal", "current_below_70", "falling_fast")}
    roc = np.zeros(len(org))
    for q in PIDS:
        d = P[q].df; k = pid == q; o = org[k]
        g = d.cgm_in.values.astype(float)
        roc[k] = (g[o] - g[o - 3]) / 15.0
        meals = np.cumsum(np.r_[0, d.carbs.values > 0])
        sit["overnight"][k] = d.index.hour.values[o] < 6
        sit["after_meal"][k] = (meals[o + 1] - meals[np.maximum(o - 24, 0)]) > 0
        sit["current_below_70"][k] = d.cgm.values[o] < 70
    assert np.isfinite(roc).all()
    sit["falling_fast"] = roc <= FALL
    sit = {"all": np.ones(len(org), bool), **sit}

    srows, sp_rows, au_rows = [], [], []
    fr = np.round(np.arange(0, 0.501, 0.05), 2)
    for n in MODELS:
        for j, h in enumerate(HZ):
            w, mu, sd = (a[:, j] if a.ndim == 2 else a[:, j, :] for a in mix[(n, "test")])
            y = Y["test"][:, j]; ps = E.per_sample(y, w, mu, sd)
            l, u = ps[("int", 0.95)]; cov = ((y >= l) & (y <= u)).astype(float)
            for name, m in sit.items():
                if not m.any():
                    continue
                ag = E.aggregate(ps, m)
                num = np.array([cov[m & (pid == q)].sum() for q in PIDS]); den = np.array([(m & (pid == q)).sum() for q in PIDS], float)
                lo, hi = boot_ci(num, den, B)
                srows.append(dict(model=n, horizon_min=h * D.DT, situation=name, n=int(m.sum()), n_patients=int((den > 0).sum()),
                                  PICP95=ag["PICP95"], PICP95_lo=lo, PICP95_hi=hi, MPIW95=ag["MPIW95"], CRPS=ag["CRPS"],
                                  CalErr_MAE=ag["CalErr_MAE"], RMSE=ag["RMSE"]))
            # ------------------------------------------------------ sparsification (D46)
            if n == "Persistence":
                continue                                                 # constant SD: no ranking
            err2 = (y - ps["m"]) ** 2
            for key, unc in (("model_sd", ps["sd"]), ("rate_of_change", np.abs(roc)), ("oracle", err2)):
                per = []
                for q in PIDS:
                    k = np.flatnonzero(pid == q)
                    e = err2[k][np.argsort(unc[k], kind="stable")]       # most certain first
                    c = np.sqrt([e[:int(round((1 - f) * len(e)))].mean() for f in fr])
                    per.append(c / c[0])
                per = np.array(per)
                for i, f in enumerate(fr):
                    sp_rows.append(dict(model=n, horizon_min=h * D.DT, ranking=key, discarded=f, rel_rmse=per[:, i].mean()))
                au_rows += [dict(model=n, horizon_min=h * D.DT, ranking=key, pid=q, curve_area=np.trapezoid(c, fr), rel_rmse_at_20=c[4])
                            for q, c in zip(PIDS, per)]
        print("situations/sparsification", n, flush=True)
    pd.DataFrame(srows).to_csv(OUT / "08_situations.csv", index=False)
    sp = pd.DataFrame(sp_rows); sp.to_csv(OUT / "08_sparsification.csv", index=False)
    au = pd.DataFrame(au_rows)
    orc = au[au.ranking == "oracle"].set_index(["model", "horizon_min", "pid"]).curve_area
    au = au[au.ranking != "oracle"].copy()
    au["AUSE"] = au.curve_area.values - orc.loc[list(zip(au.model, au.horizon_min, au.pid))].values
    summ = []
    for (n, hm), g in au.groupby(["model", "horizon_min"]):
        a = g[g.ranking == "model_sd"].set_index("pid").loc[PIDS]; r = g[g.ranking == "rate_of_change"].set_index("pid").loc[PIDS]
        for key, v in (("model_sd", a), ("rate_of_change", r)):
            lo, hi = boot_ci(v.AUSE.values, np.ones(len(PIDS)), B)
            summ.append(dict(model=n, horizon_min=hm, ranking=key, AUSE=v.AUSE.mean(), AUSE_lo=lo, AUSE_hi=hi,
                             rel_rmse_at_20=v.rel_rmse_at_20.mean(),
                             sd_better_in=int((a.AUSE < r.AUSE).sum()), p_wilcoxon_sd_vs_roc=float(wilcoxon(a.AUSE, r.AUSE).pvalue)))
    pd.DataFrame(summ).to_csv(OUT / "08_ause.csv", index=False)

    # ------------------------------------------------------------------ figures (aggregates only)
    show = ["DeepEnsemble", "Transformer-MDN", "UKF", "EKF"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, hm in zip(axs, (30, 60)):
        c = cur[(cur.level == 70) & (cur.horizon_min == hm)]
        for n in show:
            g = c[(c.model == n) & (c.rule == "prob")].sort_values("fa_per_day"); ax.plot(g.fa_per_day, g.sensitivity, label=n)
        g = c[c.model == "CurrentCGM"].sort_values("fa_per_day"); ax.plot(g.fa_per_day, g.sensitivity, "k--", label="current CGM")
        ax.set_title(f"horizon {hm} min"); ax.set_xlabel("false alarms per day"); ax.set_xlim(0, 3)
    axs[0].set_ylabel("episode sensitivity (< 70 mg/dL)"); axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "08_operating_curves.png", dpi=140); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, hm in zip(axs, (30, 60)):
        c = sp[sp.horizon_min == hm]
        for n in show:
            g = c[(c.model == n) & (c.ranking == "model_sd")]; ax.plot(g.discarded, g.rel_rmse, label=n)
        for key, st in (("rate_of_change", "k--"), ("oracle", "k:")):
            g = c[(c.model == "DeepEnsemble") & (c.ranking == key)]; ax.plot(g.discarded, g.rel_rmse, st, label=key + " (ensemble errors)")
        ax.set_title(f"horizon {hm} min"); ax.set_xlabel("fraction discarded (most uncertain first)")
    axs[0].set_ylabel("RMSE of the rest / RMSE of all"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "08_sparsification.png", dpi=140); plt.close(fig)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

