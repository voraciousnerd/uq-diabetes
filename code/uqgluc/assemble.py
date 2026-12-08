"""Load every model's predictive mixtures of a run on the identical (patient, origin) pairs. Shared by run_eval / run_e04."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from . import data as D

HZ = list(D.HORIZONS)


def load(data_dir, run, twin_dir=None, twin_names=("EKF", "UKF"), dl_dir=None):
    run = Path(run); twin = Path(twin_dir) if twin_dir else run / "twin"; dl = Path(dl_dir) if dl_dir else run / "dl"
    P = {p.pid: p for p in D.load_all(data_dir)}
    idx = np.load(dl / "index.npz", allow_pickle=True)
    dl_models = sorted({f.name[:-len("_test.npz")] for f in dl.glob("*_test.npz")})
    has_twin = len(list(twin.glob("*.npz"))) == 12
    Y = {s: idx[f"{s}_y"] for s in ("val", "test")}
    last = {s: np.array([P[p].df.cgm.values[o] for p, o in zip(idx[f"{s}_pid"], idx[f"{s}_origin"])]) for s in ("val", "test")}
    rv = ((Y["val"] - last["val"][:, None]) ** 2).mean(0)                    # D34: persistence variance from val residuals
    mix = {}
    for s in ("val", "test"):
        mix[("Persistence", s)] = (np.ones(Y[s].shape + (1,)), np.repeat(last[s][:, None], len(HZ), 1)[..., None],
                                   np.broadcast_to(np.sqrt(rv), Y[s].shape)[..., None].copy())
        if has_twin:
            pids, org = idx[f"{s}_pid"], idx[f"{s}_origin"]
            for n in twin_names:
                mu = np.empty((len(org), len(HZ))); var = np.empty_like(mu)
                for pid in np.unique(pids):
                    z = np.load(twin / f"{pid}.npz"); m = pids == pid
                    rows = np.searchsorted(z["origins"], org[m]); assert np.all(z["origins"][rows] == org[m]), "twin origin missing"
                    for j, h in enumerate(HZ):
                        mu[m, j] = z[f"{n}_mu"][rows, h - 1]; var[m, j] = z[f"{n}_var"][rows, h - 1]
                mix[(n, s)] = (np.ones(mu.shape + (1,)), mu[..., None], np.sqrt(np.maximum(var, 1e-6))[..., None])
        for n in dl_models:
            z = np.load(dl / f"{n}_{s}.npz"); mix[(n, s)] = (z["w"], z["mu"], z["sd"])
    models = ["Persistence"] + (list(twin_names) if has_twin else []) + dl_models
    return dict(P=P, idx=idx, Y=Y, mix=mix, models=models, has_twin=has_twin, twin=twin, dl=dl)

