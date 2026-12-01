"""
Benchmark: digital-twin Bayesian filters vs probabilistic deep nets on OhioT1DM.

    python experiments/run_benchmark.py --data OhioT1DM --out results/E01_baseline
    python experiments/run_benchmark.py --synthetic --quick --out results/smoke   # smoke test

Writes to --out:
    config.json, patients.csv, filter_params.csv,
    metrics_overall.csv, metrics_by_range.csv, metrics_per_patient.csv, bootstrap_ci.csv,
    latency.csv, figures/*.png, summary.md, preds.npz (git-ignored)
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import uqgluc as ug  # noqa: E402

warnings.filterwarnings("ignore")
H = ug.HORIZONS
BASE = ["Persistence", "KF", "EKF", "UKF", "DNN", "MC-dropout", "Ensemble"]


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="OhioT1DM")
    a.add_argument("--out", default="results/run")
    a.add_argument("--synthetic", action="store_true")
    a.add_argument("--quick", action="store_true", help="few iterations, for smoke tests")
    a.add_argument("--filters", default="KF,EKF,UKF")
    a.add_argument("--pids", default="", help="comma-separated subset")
    a.add_argument("--n-jobs", type=int, default=6)
    a.add_argument("--filter-iters", type=int, default=300)
    a.add_argument("--L", type=int, default=12)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--ens", type=int, default=5)
    a.add_argument("--mc", type=int, default=50)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--n-boot", type=int, default=2000)
    return a.parse_args()


def cohort(pid):
    return "2018" if pid in {"559", "563", "570", "575", "588", "591"} else "2020"


def main():
    args = parse()
    if args.quick:
        args.filter_iters, args.epochs, args.ens, args.mc, args.n_boot = 15, 3, 2, 5, 200
    out = Path(args.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=2)
    L = args.L
    T0 = time.time()

    # ---------------------------------------------------------------- data
    data_dir = args.data
    if args.synthetic:
        data_dir = ug.simulate_ohio_like(out / "synthetic_ohio", n_patients=3, days_train=14, days_test=6)
    pids = [p for p in args.pids.split(",") if p] or None
    patients = ug.load_dataset(data_dir, pids=pids)
    assert patients, f"no *-ws-training.xml found under {data_dir}"
    pd.DataFrame([dict(pid=p.pid, cohort=cohort(p.pid), train_steps=p.split, val_steps=len(p.full) - p.split,
                       test_steps=len(p.test), cgm_missing_pct=round(100 * p.full.cgm.isna().mean(), 1),
                       mean_cgm=round(p.full.cgm.mean(), 1), sd_cgm=round(p.full.cgm.std(), 1),
                       pct_below70=round(100 * (p.full.cgm < 70).mean(), 2),
                       ref_basal=round(p.full.attrs["u_ref"], 2)) for p in patients]
                 ).to_csv(out / "patients.csv", index=False)
    print(f"[data] {len(patients)} patients from {data_dir}")

    # ---------------------------------------------------------------- filters (personalised)
    filt_names = [f for f in args.filters.split(",") if f]
    t0 = time.time()
    fil = ug.run_filters(patients, n_jobs=min(args.n_jobs, len(patients)), L=L, horizons=H,
                         maxiter=args.filter_iters, models=tuple(filt_names))
    print(f"[filters] fitted in {time.time() - t0:.0f}s")
    rows, lat = [], []
    for f in fil:
        for n, m in f["models"].items():
            par = m["par"] if m["par"] is not None else dict(zip(ug.LinearKF.NAMES, m["theta"]))
            rows.append(dict(pid=f["pid"], model=n, **{k: float(v) for k, v in par.items()}))
            lat.append(dict(model=n, pid=f["pid"], fit_s=m["fit_s"], step_ms=m["step_ms"],
                            forecast_ms=m["forecast_ms"]))
    pd.DataFrame(rows).to_csv(out / "filter_params.csv", index=False)

    # ---------------------------------------------------------------- neural nets (pooled)
    scaler = ug.make_scaler(pd.concat([q.full.iloc[:q.split] for q in patients]))

    def windows(part):
        Xs, Ys, T, P = [], [], [], []
        for q in patients:
            z = q.full.cgm.values
            if part == "tr":   df, o = q.full, ug.make_origins(z, L, H, hi=q.split - max(H))
            elif part == "va": df, o = q.full, ug.make_origins(z, L, H, lo=q.split)
            else:              df, o = q.test, ug.make_origins(q.test.cgm.values, L, H)
            Xs.append(ug.dnn_windows(df, o, scaler, L, H)); Ys.append(ug.targets(df, o, H))
            T.append(df.index[o]); P += [q.pid] * len(o)
        return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(T), np.array(P)

    Xtr, Ytr, _, _ = windows("tr"); Xva, Yva, _, _ = windows("va"); Xte, Yte, Tte, Pte = windows("te")
    print(f"[nn] windows train {Xtr.shape} val {Xva.shape} test {Xte.shape}")
    t0 = time.time()
    kw = dict(L_past=L, epochs=args.epochs)
    plain = ug.train_net(Xtr, Ytr, Xva, Yva, p_drop=0.0, seed=args.seed, **kw); t_plain = time.time() - t0
    t0 = time.time()
    mcnet = ug.train_net(Xtr, Ytr, Xva, Yva, p_drop=0.2, seed=args.seed + 1, **kw); t_mc = time.time() - t0
    t0 = time.time()
    ens = [ug.train_net(Xtr, Ytr, Xva, Yva, p_drop=0.0, seed=args.seed + 10 + s, **kw) for s in range(args.ens)]
    t_ens = time.time() - t0
    print(f"[nn] trained in {t_plain + t_mc + t_ens:.0f}s")

    def nn_preds(X):
        return {"DNN": ug.predict_net(plain, X), "MC-dropout": ug.predict_net(mcnet, X, mc=args.mc),
                "Ensemble": ug.ensemble_predict(ens, X)}
    nn_val, nn_te = nn_preds(Xva), nn_preds(Xte)
    for n, obj, mc, tt in (("DNN", plain, 0, t_plain), ("MC-dropout", mcnet, args.mc, t_mc), ("Ensemble", ens, 0, t_ens)):
        lat.append(dict(model=n, pid="pooled", fit_s=tt, step_ms=0.0,
                        forecast_ms=ug.nn_latency(obj, Xte, mc=mc, n_rep=100), n_params=ug.n_params(obj)))

    # ---------------------------------------------------------------- assemble
    def cat(key, split):
        return (np.concatenate([f["models"][key][split][0] for f in fil]),
                np.concatenate([f["models"][key][split][1] for f in fil]))
    yva_f = np.concatenate([ug.targets(q.full, f["o_val"], H) for q, f in zip(patients, fil)])
    yte_f = np.concatenate([ug.targets(q.test, f["o_te"], H) for q, f in zip(patients, fil)])
    assert np.allclose(yva_f, Yva) and np.allclose(yte_f, Yte), "filter and NN origins must match"

    val, test = {}, {}
    last = lambda X: X[:, L - 1, 0:1] * 50 + 140
    mu_v = np.repeat(last(Xva), len(H), 1); rv = ((Yva - mu_v) ** 2).mean(0)
    val["Persistence"] = dict(y=Yva, mu=mu_v, var=np.tile(rv, (len(Yva), 1)))
    test["Persistence"] = dict(y=Yte, mu=np.repeat(last(Xte), len(H), 1), var=np.tile(rv, (len(Yte), 1)))
    for n in filt_names:
        (mv, vv), (mt, vt) = cat(n, "val"), cat(n, "test")
        val[n] = dict(y=Yva, mu=mv, var=vv); test[n] = dict(y=Yte, mu=mt, var=vt)
    for n in nn_te:
        val[n] = dict(y=Yva, mu=nn_val[n][0], var=nn_val[n][1])
        test[n] = dict(y=Yte, mu=nn_te[n][0], var=nn_te[n][1])
    base = [b for b in BASE if b in test]
    for n in base:
        lo, hi = ug.conformal_interval(val[n]["y"], val[n]["mu"], val[n]["var"], test[n]["mu"], test[n]["var"])
        test[n + "+CP"] = dict(y=Yte, mu=test[n]["mu"], var=None, lo=lo, hi=hi)
    np.savez_compressed(out / "preds.npz", Pte=Pte, Tte=Tte.astype("datetime64[m]").astype(str),
                        **{f"{n}__{k}": v for n, d in test.items() for k, v in d.items() if v is not None})

    # ---------------------------------------------------------------- metrics
    tab = ug.metrics_table(test); tab.to_csv(out / "metrics_overall.csv", index=False)
    ug.metrics_table({k: v for k, v in test.items() if k in base}, by_range=True).to_csv(
        out / "metrics_by_range.csv", index=False)
    pp = []
    for pid in np.unique(Pte):
        m = Pte == pid
        for n in test:
            d = test[n]
            for j, h in enumerate(H):
                r = ug.evaluate(d["y"][m, j], d["mu"][m, j], None if d.get("var") is None else d["var"][m, j],
                                None if d.get("lo") is None else d["lo"][m, j],
                                None if d.get("hi") is None else d["hi"][m, j])
                pp.append(dict(pid=pid, cohort=cohort(pid), model=n, horizon_min=h * ug.DT, n=int(m.sum()), **r))
    pp = pd.DataFrame(pp); pp.to_csv(out / "metrics_per_patient.csv", index=False)

    # patient-level bootstrap of the across-patient mean (the honest unit of replication)
    rng = np.random.default_rng(args.seed)
    upid = np.unique(Pte); boot = []
    for (n, h), g in pp.groupby(["model", "horizon_min"]):
        g = g.set_index("pid").loc[upid]
        for met in ["RMSE", "MARD", "CRPS", "NLL", "PICP95", "MPIW95"]:
            if met not in g or g[met].isna().all():
                continue
            v = g[met].values
            bs = v[rng.integers(0, len(v), (args.n_boot, len(v)))].mean(1)
            boot.append(dict(model=n, horizon_min=h, metric=met, mean=v.mean(),
                             ci_lo=np.quantile(bs, .025), ci_hi=np.quantile(bs, .975)))
    pd.DataFrame(boot).to_csv(out / "bootstrap_ci.csv", index=False)
    lat = pd.DataFrame(lat); lat.to_csv(out / "latency.csv", index=False)

    # ---------------------------------------------------------------- figures
    filt_nn = [b for b in base if b != "Persistence"]
    fig, axs = plt.subplots(1, len(H) + 1, figsize=(5 * (len(H) + 1), 4.2))
    for j, h in enumerate(H):
        ax = axs[j]
        for n in filt_nn:
            lv, ob = ug.calibration_curve(test[n]["y"][:, j], test[n]["mu"][:, j], test[n]["var"][:, j])
            ax.plot(lv, ob, "o-", ms=3, label=n)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(title=f"Reliability diagram, {h * ug.DT} min", xlabel="nominal coverage", ylabel="empirical coverage")
        ax.legend(fontsize=8)
    ax = axs[-1]
    for n in filt_nn:
        for suf, mk in (("", "o"), ("+CP", "s")):
            r = tab[(tab.model == n + suf) & (tab.horizon_min == 60)].iloc[0]
            ax.scatter(r.MPIW95, r.PICP95, marker=mk, s=50, label=n + suf)
    ax.axhline(.95, c="k", ls="--", lw=1)
    ax.set(xlabel="MPIW95 (mg/dL)", ylabel="PICP95", title="Coverage vs sharpness, 60 min")
    ax.legend(fontsize=6, ncol=2)
    plt.tight_layout(); plt.savefig(out / "figures/calibration.png", dpi=130); plt.close()

    show = [n for n in ["EKF", "UKF", "Ensemble"] if n in test]
    idx = np.flatnonzero(Pte == Pte[0])[:288]
    fig, axs = plt.subplots(len(show), 1, figsize=(12, 2.8 * len(show)), sharex=True)
    for ax, n in zip(np.atleast_1d(axs), show):
        mu, sd, y = test[n]["mu"][idx, -1], np.sqrt(test[n]["var"][idx, -1]), test[n]["y"][idx, -1]
        t = Tte[idx] + np.timedelta64(H[-1] * ug.DT, "m")
        ax.fill_between(t, mu - 1.96 * sd, mu + 1.96 * sd, alpha=.3, label="95% PI")
        ax.plot(t, mu, label="forecast"); ax.plot(t, y, "k.", ms=3, label="CGM")
        ax.axhline(70, c="r", lw=.6); ax.axhline(180, c="orange", lw=.6)
        ax.set_title(f"{n} - patient {Pte[0]}, {H[-1] * ug.DT}-min ahead"); ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout(); plt.savefig(out / "figures/example_forecasts.png", dpi=130); plt.close()

    # ---------------------------------------------------------------- summary
    cols = ["model", "RMSE", "MARD", "NLL", "CRPS", "CalErr", "PICP95", "MPIW95"]
    latm = lat.groupby("model")[["fit_s", "step_ms", "forecast_ms"]].mean().round(3)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write(f"# Run `{out.name}`\n\nData: `{data_dir}` - {len(patients)} patients, "
                 f"{len(Yte)} test origins. Runtime {time.time() - T0:.0f}s.\n\n")
        for h in H:
            t_ = tab[tab.horizon_min == h * ug.DT][cols].round(3)
            fh.write(f"## {h * ug.DT}-min horizon\n\n{t_.to_markdown(index=False)}\n\n")
        fh.write(f"## Compute cost (mean over patients)\n\n{latm.to_markdown()}\n\n"
                 "`step_ms` = one filter predict+update; `forecast_ms` = one 60-min forecast "
                 "(NN: one batch-1 forward incl. all MC passes / members).\n")
    print(open(out / "summary.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
