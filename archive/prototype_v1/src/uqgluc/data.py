"""OhioT1DM loading, 5-min gridding, derived inputs, forecast origins."""
from __future__ import annotations
import numpy as np, pandas as pd
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

DT = 5                                   # minutes per grid step
TSF = "%d-%m-%Y %H:%M:%S"                # OhioT1DM timestamp format
HORIZONS = (6, 12)                       # 30 and 60 minutes


# =============================================================================
# 1. Data loading
# =============================================================================
def _ts(s):
    return pd.to_datetime(s, format=TSF)


def load_patient(path, u_ref=None):
    """Parse one OhioT1DM XML file onto a 5-minute grid. CGM gaps stay NaN."""
    root = ET.parse(path).getroot()

    def events(tag):
        node = root.find(tag)
        return [] if node is None else list(node)

    cgm = pd.Series({_ts(e.get("ts")): float(e.get("value"))
                     for e in events("glucose_level")}, dtype=float).sort_index()
    idx = pd.date_range(cgm.index.min().floor("5min"),
                        cgm.index.max().ceil("5min"), freq="5min")
    df = pd.DataFrame(index=idx)
    df["cgm"] = cgm.resample("5min").mean().reindex(idx)

    # basal: step function; temp_basal overrides it during [ts_begin, ts_end)
    b = pd.Series({_ts(e.get("ts")): float(e.get("value"))
                   for e in events("basal")}, dtype=float).sort_index()
    if len(b):
        basal = b.reindex(b.index.union(idx)).ffill().reindex(idx).bfill()
    else:
        basal = pd.Series(0.0, index=idx)
    for e in events("temp_basal"):
        m = (idx >= _ts(e.get("ts_begin"))) & (idx < _ts(e.get("ts_end")))
        basal[m] = float(e.get("value"))
    df["basal"] = basal.values

    # NOTE: extended ("square"/"dual") boluses are treated as instantaneous here.
    bol = pd.Series({_ts(e.get("ts_begin")): float(e.get("dose"))
                     for e in events("bolus")}, dtype=float)
    df["bolus"] = bol.resample("5min").sum().reindex(idx).fillna(0.0) if len(bol) else 0.0
    meal = pd.Series({_ts(e.get("ts")): float(e.get("carbs"))
                      for e in events("meal")}, dtype=float)
    df["carbs"] = meal.resample("5min").sum().reindex(idx).fillna(0.0) if len(meal) else 0.0
    return add_inputs(df, u_ref)


def _gamma_kernel(peak_min, length_min, dt=DT):
    t = np.arange(0, length_min, dt, dtype=float)
    k = (t / peak_min ** 2) * np.exp(-t / peak_min)
    return k / k.sum()


def add_inputs(df, u_ref=None):
    """Derived inputs. u_ref = reference basal (U/h); use the TRAIN median for test files."""
    df = df.copy()
    u_ref = float(df["basal"].median()) if u_ref is None else float(u_ref)
    df.attrs["u_ref"] = u_ref
    ins_dev = df["bolus"].values + (df["basal"].values - u_ref) * DT / 60.0   # U per step
    # (a) convolved inputs for the linear KF / DNN
    df["ins_eff"] = np.convolve(ins_dev, _gamma_kernel(75, 360))[:len(df)]
    df["carb_eff"] = np.convolve(df["carbs"].values, _gamma_kernel(40, 240))[:len(df)]
    # (b) raw rates for the EKF (it models absorption itself)
    df["ins_rate"] = ins_dev / DT          # U/min
    df["carb_rate"] = df["carbs"].values / DT   # g/min
    return df


@dataclass
class Patient:
    pid: str
    full: pd.DataFrame        # whole training file (train + val portion)
    split: int                # first index of the validation portion
    test: pd.DataFrame        # held-out test file


def load_dataset(data_dir, val_frac=0.2, pids=None):
    """Pairs {pid}-ws-training.xml / {pid}-ws-testing.xml found anywhere under data_dir."""
    data_dir = Path(data_dir)
    pats = []
    for tr in sorted(data_dir.rglob("*-ws-training.xml")):
        pid = tr.name.split("-")[0]
        te = next(iter(data_dir.rglob(f"{pid}-ws-testing.xml")), None)
        if te is None or (pids and pid not in pids):
            continue
        full = load_patient(tr)
        u_ref = full.attrs["u_ref"]
        pats.append(Patient(pid, full, int(len(full) * (1 - val_frac)), load_patient(te, u_ref)))
    return pats


def make_origins(z, L=12, horizons=HORIZONS, lo=0, hi=None):
    """Forecast origins t where the last L CGM values and all targets t+h exist."""
    N = len(z); Hm = max(horizons); hi = N if hi is None else hi
    ok = ~np.isnan(z)
    past = np.convolve(ok.astype(int), np.ones(L, int), "full")[:N] == L      # z[t-L+1..t] all present
    t = np.arange(N)
    good = past & (t >= lo) & (t < hi) & (t + Hm < N)
    for h in horizons:
        good &= np.r_[ok[h:], np.zeros(h, bool)]
    return np.flatnonzero(good)

