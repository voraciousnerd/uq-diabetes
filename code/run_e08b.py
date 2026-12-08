"""E08b: hypoglycaemia alarms with a MINIMUM warning time (decision D48; exploratory, defined after seeing E08).
Usage: python run_e08b.py <data_dir> <E01_run_dir> <E08_out_dir>
  ->  08b_alarms.csv, 08b_vs_current.csv, 08b_operating_curves.csv, figures/08b_operating_curves.png, environment.json"""
import sys, json, platform
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.evaluate as E, uqgluc.assemble as A, uqgluc.events as EV
import run_e08 as R

LEVEL, LOCK = 70.0, 30 // D.DT
WAITS = {6: (0, 3), 12: (0, 3, 6)}            # horizon (steps) -> minimum warning (steps)


class SeriesW(R.Series):
    """R.Series, but an episode counts only if an alarm is raised in [T-h, T-w] (w = 0 reproduces E08)."""

    def __init__(self, t_elig, onsets_all, onsets_split, h, n_origins, w):
        super().__init__(t_elig, onsets_all, onsets_split, h, n_origins)
        self.onsets_all, self.w = onsets_all, w
        if w:
            a = np.searchsorted(t_elig, onsets_split - h, "left"); b = np.searchsorted(t_elig, onsets_split - w, "right")
            ok = b > a
            self.onset, self.a, self.b = onsets_split[ok], a[ok], b[ok]

    def late(self, score, thr):
        """Raised alarms followed by an onset less than w steps later (neither detection nor false alarm)."""
        al = R.raise_alarms(np.flatnonzero(score >= thr), self.t, LOCK)
        al = al[self.true[al]]
        gap = self.onsets_all[np.searchsorted(self.onsets_all, self.t[al], "right")] - self.t[al]
        return int((gap < self.w).sum())


def _selftest():
    t = np.arange(0, 20); on = np.array([10]); sc = np.zeros(20); sc[8] = 1             # alarm 2 steps before onset
    assert SeriesW(t, on, on, 6, 288, 0).evaluate(sc, 0.5, 6)[:3] == (1, 1, 0)
    s = SeriesW(t, on, on, 6, 288, 3)
    assert s.evaluate(sc, 0.5, 6)[:3] == (0, 1, 0) and s.late(sc, 0.5) == 1
    sc = np.zeros(20); sc[7] = 1                                                        # exactly w ahead counts
    assert s.evaluate(sc, 0.5, 6)[:3] == (1, 1, 0) and s.late(sc, 0.5) == 0


def main():
    DATA, RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); (OUT / "figures").mkdir(parents=True, exist_ok=True)
    EV._selftest(); R._selftest(); _selftest()
    json.dump(dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, platform=platform.platform(),
                   note="E08/E08b: CPU post-processing of saved E01 predictions; no training"), open(OUT / "environment.json", "w"), indent=1)
    S = A.load(DATA, RUN); P, idx, mix, MODELS = S["P"], S["idx"], S["mix"], S["models"]
    PIDS = sorted(P); HZ = list(D.HORIZONS)
    SEL = {s: {q: np.flatnonzero(idx[f"{s}_pid"] == q)[np.argsort(idx[f"{s}_origin"][idx[f"{s}_pid"] == q])] for q in PIDS} for s in ("val", "test")}
    ORG = {s: {q: idx[f"{s}_origin"][SEL[s][q]].astype(int) for q in PIDS} for s in ("val", "test")}
    B = np.random.default_rng(0).integers(0, len(PIDS), (R.NBOOT, len(PIDS)))
    epi = {q: EV.episodes(P[q].df.cgm.values.astype(float), LEVEL) for q in PIDS}
    rows, curves, vs = [], [], []
    for j, h in enumerate(HZ):
        el, base = {}, {}
        for s in ("val", "test"):
            el[s], base[s] = [], []
            for q in PIDS:
                d = P[q].df; cgm = d.cgm.values.astype(float); onsets, ongoing = epi[q]
                m = (cgm[ORG[s][q]] >= LEVEL) & ~ongoing[ORG[s][q]]
                region = d.scored.values if s == "test" else (d.part.values == "val")
                el[s].append(SEL[s][q][m])
                base[s].append((ORG[s][q][m], onsets, onsets[region[onsets]], h, len(ORG[s][q])))
        jobs = []
        for n in MODELS:
            p_sc, m_sc = {}, {}
            for s in ("val", "test"):
                w, mu, sd = (a[:, j] if a.ndim == 2 else a[:, j, :] for a in mix[(n, s)])
                p_all = E.cdf(w, mu, sd, np.full(len(mu), LEVEL)); mean = E.moments(w, mu, sd)[0]
                p_sc[s] = [p_all[i] for i in el[s]]; m_sc[s] = [-mean[i] for i in el[s]]
            jobs += [(n, "prob", p_sc), (n, "mean", m_sc)]
        cur = ("CurrentCGM", "current", {s: [-P[q].df.cgm.values.astype(float)[x[0]] for q, x in zip(PIDS, base[s])] for s in ("val", "test")})
        jobs = [cur] + jobs

        for wait in WAITS[h]:
            ser = {s: [SeriesW(*x, wait) for x in base[s]] for s in ("val", "test")}
            ref = {}
            for n, rule, sc in jobs:
                for budget in R.BUDGETS:
                    best = R.choose(ser["val"], sc["val"], LOCK, budget)
                    if best is None:
                        print("no threshold within budget", h, wait, n, rule, budget, flush=True); continue
                    r, warn = R.pool(ser["test"], sc["test"], best[2], LOCK)
                    tot = r.sum(0); lo, hi = R.boot_ci(r[:, 0], r[:, 1], B)
                    late = sum(s.late(x, best[2]) for s, x in zip(ser["test"], sc["test"])) if wait else 0
                    key = dict(horizon_min=h * D.DT, min_warning_min=wait * D.DT, model=n, rule=rule, budget=budget)
                    rows.append(dict(**key, threshold=best[2] if rule == "prob" else -best[2], val_sens=best[0], val_fa_per_day=best[1],
                                     n_episodes=int(tot[1]), detected=int(tot[0]), sensitivity=tot[0] / tot[1], sens_lo=lo, sens_hi=hi,
                                     fa_per_day=tot[2] / tot[4], late_alarms=late, n_alarms=int(tot[3]),
                                     warn_median_min=float(np.median(warn)) if len(warn) else np.nan))
                    if rule == "current":
                        ref[budget] = r
                    elif budget in ref:
                        den = r[:, 1]; assert np.all(den == ref[budget][:, 1])
                        diff = r[:, 0] - ref[budget][:, 0]; lo, hi = R.boot_ci(diff, den, B)
                        vs.append(dict(**key, diff_sens=diff.sum() / den.sum(), diff_lo=lo, diff_hi=hi,
                                       fa_per_day=tot[2] / tot[4], fa_per_day_current=ref[budget][:, 2].sum() / ref[budget][:, 4].sum()))
                cand = R.candidates(sc["test"])
                for thr in cand[::max(1, len(cand) // 600)]:
                    tot = R.pool(ser["test"], sc["test"], thr, LOCK)[0].sum(0)
                    if tot[2] / tot[4] > 3:
                        break
                    curves.append(dict(horizon_min=h * D.DT, min_warning_min=wait * D.DT, model=n, rule=rule,
                                       sensitivity=tot[0] / tot[1], fa_per_day=tot[2] / tot[4]))
                print("done", h * D.DT, wait * D.DT, n, rule, flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "08b_alarms.csv", index=False)
    pd.DataFrame(vs).to_csv(OUT / "08b_vs_current.csv", index=False)
    cur = pd.DataFrame(curves); cur.to_csv(OUT / "08b_operating_curves.csv", index=False)

    # check: W = 0 must reproduce E08 exactly
    old = pd.read_csv(OUT / "08_alarms.csv")
    old = old[(old.level == 70) & (old.lockout_min == 30) & old.choice.str.startswith("budget")].copy()
    old["budget"] = old.choice.str.split("_").str[1].astype(float)
    m = res[res.min_warning_min == 0].merge(old, on=["horizon_min", "model", "rule", "budget"], suffixes=("", "_e08"))
    assert len(m) == (res.min_warning_min == 0).sum() and np.all(m.detected == m.detected_e08) and np.allclose(m.fa_per_day, m.fa_per_day_e08)
    print("W=0 reproduces E08:", len(m), "rows", flush=True)

    panels = [(30, 0), (30, 15), (60, 0), (60, 15), (60, 30)]
    fig, axs = plt.subplots(1, len(panels), figsize=(17, 3.6), sharey=True)
    for ax, (hm, wm) in zip(axs, panels):
        c = cur[(cur.horizon_min == hm) & (cur.min_warning_min == wm)]
        for n in ("DeepEnsemble", "Transformer-MDN", "UKF", "EKF"):
            g = c[(c.model == n) & (c.rule == "prob")].sort_values("fa_per_day"); ax.plot(g.fa_per_day, g.sensitivity, label=n)
        g = c[c.model == "CurrentCGM"].sort_values("fa_per_day"); ax.plot(g.fa_per_day, g.sensitivity, "k--", label="current CGM")
        ax.set_title(f"H {hm} min, warning >= {wm} min"); ax.set_xlabel("false alarms per day"); ax.set_xlim(0, 3)
    axs[0].set_ylabel("episode sensitivity"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "08b_operating_curves.png", dpi=130)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

