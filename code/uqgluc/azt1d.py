"""AZT1D (Mendeley Data 10.17632/gk9m674wcx.1, CC BY 4.0) -> the same Patient objects as uqgluc.data (decisions D56, D57)."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from . import data as D

DAY = 24 * 60 // D.DT
BASAL_MAX, MAX_INVALID, MIN_DAYS, MIN_COVERAGE, TEST_DAYS = 15.0, 0.05, 24, 0.70, 10


def load_one(csv):
    """Returns (Patient or None, audit row)."""
    sid = int(Path(csv).stem.split()[-1])
    r = pd.read_csv(csv).rename(columns={"Readings (CGM / BGM)": "CGM"})
    r["t"] = pd.to_datetime(r.EventDateTime, errors="coerce"); r = r.dropna(subset=["t"]).sort_values("t", kind="stable")
    for c in ("Basal", "TotalBolusInsulinDelivered", "CarbSize", "CGM"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r = r[r.t >= r.t[r.Basal.notna()].min()]                                  # from the first basal entry on
    invalid = float((r.Basal.dropna() > BASAL_MAX).mean())
    ev = r[(r.TotalBolusInsulinDelivered.fillna(0) > 0) | (r.CarbSize.fillna(0) > 0)]
    n_ev = len(ev)
    ev = ev.drop_duplicates(subset=["t", "TotalBolusInsulinDelivered", "CarbSize", "BolusType"])
    r["bin"] = r.t.dt.round("5min"); evb = ev.t.dt.round("5min")
    idx = pd.date_range(r.bin.min(), r.bin.max(), freq="5min")
    g = pd.DataFrame(index=idx)
    g["cgm"] = r.groupby("bin").CGM.mean().reindex(idx)
    basal = r.Basal.where(r.Basal <= BASAL_MAX).groupby(r.bin).mean().reindex(idx).ffill().bfill()
    g["basal_rate"] = basal.values
    g["bolus"] = ev.TotalBolusInsulinDelivered.fillna(0).groupby(evb).sum().reindex(idx).fillna(0).values
    g["insulin"] = g.basal_rate * D.DT / 60.0 + g.bolus
    g["carbs"] = ev.CarbSize.fillna(0).groupby(evb).sum().reindex(idx).fillna(0).values
    t_test0 = idx[-1] - pd.Timedelta(days=TEST_DAYS)
    g["part"] = np.where(idx < t_test0, "fit", "test")
    g["scored"] = (g.part == "test") & (idx >= t_test0 + pd.Timedelta(minutes=60)) & g.cgm.notna()
    g["cgm_in"] = D.interp_short_gaps(g.cgm.values)
    days = len(idx) / DAY; cov = float(g.cgm.notna().mean())
    why = ([f"invalid basal {invalid:.1%}"] if invalid > MAX_INVALID else []) + ([f"only {days:.1f} days"] if days < MIN_DAYS else []) \
        + ([f"CGM coverage {cov:.1%}"] if cov < MIN_COVERAGE else [])
    audit = dict(subject=sid, days=round(days, 1), cgm_cov=round(cov, 3), invalid_basal=round(invalid, 4), events=n_ev,
                 duplicate_events_removed=n_ev - len(ev), basal_U_day=round(float(g.basal_rate.mean() * 24), 1),
                 bolus_U_day=round(float(g.bolus.sum() / days), 1), carbs_g_day=round(float(g.carbs.sum() / days)),
                 excluded="; ".join(why))
    assert np.isfinite(g[["insulin", "carbs", "basal_rate"]].values).all()
    p = None if why else D.Patient(f"A{sid:02d}", "AZT1D", "", g, t_test0, {})
    return p, audit


def load_all(root):
    files = sorted((f for f in (Path(root) / "CGM Records").rglob("*.csv") if not f.name.startswith("._")),
                   key=lambda f: int(f.stem.split()[-1]))
    out = [load_one(f) for f in files]
    return [p for p, _ in out if p is not None], pd.DataFrame([a for _, a in out])

