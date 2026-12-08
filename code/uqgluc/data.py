"""OhioT1DM -> per-patient 5-min grid with fit / val / test parts (decisions D2-D9 in DECISIONS.md)."""
from __future__ import annotations
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np, pandas as pd

DT = 5                         # min per step (CGM every 5 min, Marling & Bunescu 2020)
TSF = "%d-%m-%Y %H:%M:%S"
HORIZONS = (6, 12)             # 30, 60 min (D5)
MAX_GAP_STEPS = 5              # interpolate input gaps of <= 30 min between observations (D7)
VAL_FRAC = 0.2                 # D4
COHORT_2018 = {"559", "563", "570", "575", "588", "591"}


def _ts(x):
    return pd.to_datetime(x, format=TSF)


def parse_xml(path):
    root = ET.parse(path).getroot()
    ev = lambda tag: [] if root.find(tag) is None else list(root.find(tag))
    df = lambda tag, cols: pd.DataFrame([{c: e.get(c) for c in cols} for e in ev(tag)], columns=cols)
    raw = dict(
        cgm=df("glucose_level", ["ts", "value"]),
        finger=df("finger_stick", ["ts", "value"]),
        basal=df("basal", ["ts", "value"]),
        temp_basal=df("temp_basal", ["ts_begin", "ts_end", "value"]),
        bolus=df("bolus", ["ts_begin", "ts_end", "type", "dose"]),
        meal=df("meal", ["ts", "type", "carbs"]),
    )
    for k, d in raw.items():
        for c in d.columns:
            if c.startswith("ts"):
                d[c] = _ts(d[c])
            elif c in ("value", "dose", "carbs"):
                d[c] = d[c].astype(float)
    return root.get("id"), root.get("insulin_type"), raw


def _merge(a, b):
    return {k: pd.concat([a[k], b[k]], ignore_index=True) for k in a}


def build_grid(raw):
    """All channels on one 5-min grid. Returns DataFrame + parsing diagnostics."""
    c = raw["cgm"].copy()
    c["bin"] = c.ts.dt.round("5min")
    diag = dict(cgm_samples=len(c), cgm_bin_collisions=int(c.bin.duplicated().sum()))
    idx = pd.date_range(c.bin.min(), c.bin.max(), freq="5min")
    g = pd.DataFrame(index=idx)
    g["cgm"] = c.groupby("bin").value.mean().reindex(idx)

    # basal rate (U/h) as step function, temp_basal overrides (0 = suspension), D9
    b = raw["basal"].sort_values("ts")
    rate = pd.Series(np.nan, index=idx)
    if len(b):
        rate = b.set_index("ts").value.groupby(level=0).last().reindex(idx.union(b.ts)).ffill().reindex(idx)
    rate = rate.fillna(0.0)
    for _, r in raw["temp_basal"].iterrows():
        rate[(idx >= r.ts_begin.floor("5min")) & (idx < r.ts_end.floor("5min"))] = r.value
    g["basal_rate"] = rate.values
    ins = rate.values * DT / 60.0                                    # U per step

    # boluses: normal -> one bin; extended (square/dual) -> uniform over [ts_begin, ts_end)
    bol = np.zeros(len(idx)); pos = {t: i for i, t in enumerate(idx)}
    n_ext = 0
    for _, r in raw["bolus"].iterrows():
        i0, i1 = pos.get(r.ts_begin.floor("5min")), pos.get(r.ts_end.floor("5min"))
        if i0 is None:
            continue
        if i1 is None or i1 <= i0:
            bol[i0] += r.dose
        else:
            bol[i0:i1] += r.dose / (i1 - i0); n_ext += 1
    g["bolus"] = bol
    g["insulin"] = ins + bol                                          # U delivered per step
    carbs = np.zeros(len(idx))
    for _, r in raw["meal"].iterrows():
        i = pos.get(r.ts.floor("5min"))
        if i is not None:
            carbs[i] += r.carbs
    g["carbs"] = carbs
    diag.update(extended_boluses=n_ext, temp_basals=len(raw["temp_basal"]))
    return g, diag


def interp_short_gaps(x, max_gap=MAX_GAP_STEPS):
    """Linear interpolation of NaN runs of length <= max_gap only (D7). Used for INPUT windows."""
    s = pd.Series(x)
    isn = s.isna()
    run_id = (isn != isn.shift()).cumsum()
    run_len = isn.groupby(run_id).transform("sum")
    filled = s.interpolate(limit_area="inside")
    return np.where(isn & (run_len <= max_gap), filled, s).astype(float)


@dataclass
class Patient:
    pid: str
    cohort: str
    insulin_type: str
    df: pd.DataFrame                 # train+test on one grid; column 'part' in {fit, val, gap, test}
    t_test0: pd.Timestamp
    diag: dict = field(default_factory=dict)


def load_patient(train_xml, test_xml):
    pid, itype, rtr = parse_xml(train_xml)
    _, _, rte = parse_xml(test_xml)
    t_train1, t_test0 = rtr["cgm"].ts.max(), rte["cgm"].ts.min()
    g, diag = build_grid(_merge(rtr, rte))
    t = g.index
    is_train = t <= t_train1.round("5min")
    tr_idx = np.flatnonzero(is_train)
    cut = t[tr_idx[int(len(tr_idx) * (1 - VAL_FRAC))]]
    part = np.where(t < cut, "fit", "val").astype(object)
    part[~is_train] = "gap"
    part[t >= t_test0.round("5min")] = "test"
    g["part"] = part
    # D3: score only real test samples from 1 h after the first test sample
    g["scored"] = (part == "test") & (t >= t_test0.round("5min") + pd.Timedelta(minutes=60)) & g.cgm.notna().values
    g["cgm_in"] = interp_short_gaps(g.cgm.values)
    diag.update(train_end=str(t_train1), test_start=str(t_test0),
                train_test_gap_h=round((t_test0 - t_train1).total_seconds() / 3600, 2),
                test_cgm_samples=len(rte["cgm"]), finger_sticks=len(rtr["finger"]) + len(rte["finger"]))
    return Patient(pid, "2018" if pid in COHORT_2018 else "2020", itype, g, t_test0, diag)


def load_all(data_dir):
    data_dir = Path(data_dir)
    out = []
    for tr in sorted(data_dir.rglob("*-ws-training.xml")):
        pid = tr.name.split("-")[0]
        te = next(data_dir.rglob(f"{pid}-ws-testing.xml"))
        out.append(load_patient(tr, te))
    return out


def origins(p, part, L_hist, horizons=HORIZONS):
    """Forecast origins t (grid index) such that
       * raw CGM is observed at t, so short-gap interpolation inside the window only uses data <= t (no leakage);
       * the L_hist-step input window is complete after short-gap interpolation;
       * every target t+h is a real (never interpolated) CGM sample of `part` (for test: a scored sample, D3)."""
    d = p.df; N = len(d)
    ok_now = d.cgm.notna().values
    ok_in = ~np.isnan(d.cgm_in.values)
    win = np.convolve(ok_in.astype(int), np.ones(L_hist, int), "full")[:N] == L_hist
    tgt_ok = d.scored.values if part == "test" else (d.cgm.notna().values & (d.part.values == part))
    good = ok_now & win
    for h in horizons:
        good &= np.r_[tgt_ok[h:], np.zeros(h, bool)]
    return np.flatnonzero(good)


def targets(p, o, horizons=HORIZONS):
    return p.df.cgm.values[o[:, None] + np.array(horizons)[None, :]]

