"""HUPA-UCM (CC BY 4.0) -> the same per-patient 5-min grid as uqgluc/data.py, for the E20 blind check.

The published `Preprocessed` 5-minute glucose is linear interpolation of a 15-minute series: the real readings sit at
minute == 0 mod 15 and are integers in mg/dL (`audit_interp.py`; runs/E20_blind_hupaucm/AUDIT.md, addendum 2026-12-30).
This loader therefore writes only the real readings into `cgm` and leaves the interpolated rows missing, so that
`uqgluc.data.origins()` restricts both origins and targets to real samples on its own. The input window is filled by
the same `interp_short_gaps` every other experiment uses, which reproduces the published series exactly and introduces
no preprocessing difference between the two data sets.

Units, established from daily totals rather than assumed (`basal/day` is 5-39 U/day read as units per 5-min bin and an
impossible 0.4-3.2 U/day read as U/h): the `basal_rate` column is **units per 5-minute bin**, so it is multiplied by
60/DT to become the U/h that `uqgluc.data` and every twin expect.

Usage: python hupa.py <preprocessed_dir>      # audit the loader's own output
"""
from __future__ import annotations
import sys, csv
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from uqgluc.data import DT, VAL_FRAC, Patient, interp_short_gaps

COLS = ("time", "glucose", "calories", "heart_rate", "steps", "basal_rate", "bolus_volume_delivered", "carb_input")


def read_preprocessed(path):
    """One Preprocessed CSV -> DataFrame indexed by timestamp, numeric, with the published column names."""
    with open(path, newline="", encoding="latin-1") as fh:
        rows = list(csv.reader(fh, delimiter=";"))
    hdr = rows[0]
    missing = [c for c in COLS if c not in hdr]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    ix = {c: hdr.index(c) for c in COLS}
    rec = []
    for r in rows[1:]:
        if len(r) <= max(ix.values()):
            continue
        d = {}
        for c, i in ix.items():
            if c == "time":
                d[c] = pd.Timestamp(r[i])
            else:
                try:
                    d[c] = float(r[i])
                except ValueError:
                    d[c] = np.nan
        rec.append(d)
    df = pd.DataFrame.from_records(rec).set_index("time").sort_index()
    return df[~df.index.duplicated(keep="first")]


def build_grid(df):
    """The published rows onto a strict 5-min grid, keeping only the real (non-interpolated) glucose readings."""
    idx = pd.date_range(df.index.min().round("5min"), df.index.max().round("5min"), freq="5min")
    src = df.reindex(df.index.round("5min").drop_duplicates()) if False else df
    src = src.copy(); src.index = src.index.round("5min")
    src = src[~src.index.duplicated(keep="first")].reindex(idx)

    g = pd.DataFrame(index=idx)
    real = (idx.minute % 15 == 0)
    gl = src["glucose"].values.astype(float)
    g["cgm"] = np.where(real, gl, np.nan)                     # interpolated rows are MISSING, by design
    g["cgm_published"] = gl                                   # kept only for auditing, never used as a target

    rate_u_per_bin = np.nan_to_num(src["basal_rate"].values.astype(float), nan=0.0)
    g["basal_rate"] = rate_u_per_bin * (60.0 / DT)            # -> U/h, the convention of uqgluc.data
    g["bolus"] = np.nan_to_num(src["bolus_volume_delivered"].values.astype(float), nan=0.0)
    g["insulin"] = rate_u_per_bin + g["bolus"].values         # U delivered per step
    g["carbs"] = np.nan_to_num(src["carb_input"].values.astype(float), nan=0.0)

    diag = dict(rows_published=int(len(df)), grid_steps=int(len(idx)),
                real_cgm=int(np.isfinite(g.cgm.values).sum()),
                published_cgm=int(np.isfinite(gl).sum()),
                basal_u_per_day=float(rate_u_per_bin.sum() / max((idx[-1] - idx[0]).total_seconds() / 86400, 1e-9)),
                bolus_u_per_day=float(g["bolus"].sum() / max((idx[-1] - idx[0]).total_seconds() / 86400, 1e-9)),
                carb_g_per_day=float(g["carbs"].sum() / max((idx[-1] - idx[0]).total_seconds() / 86400, 1e-9)),
                n_bolus=int((g["bolus"].values > 0).sum()))
    return g, diag


def split(g, test_frac=0.2):
    """Chronological fit / val / test on one continuous record. HUPA-UCM has no train-test split of its own, unlike
    OhioT1DM, so one is imposed: the last `test_frac` of the record is test, and the remainder is split fit/val by
    VAL_FRAC, matching uqgluc.data. `scored` starts 1 h into test, as D3 requires."""
    t = g.index; n = len(t)
    i_test = int(n * (1 - test_frac))
    t_test0 = t[i_test]
    tr = np.arange(i_test)
    cut = t[tr[int(len(tr) * (1 - VAL_FRAC))]]
    part = np.where(t < cut, "fit", "val").astype(object)
    part[t >= t_test0] = "test"
    g["part"] = part
    g["scored"] = (part == "test") & (t >= t_test0 + pd.Timedelta(minutes=60)) & g.cgm.notna().values
    g["cgm_in"] = interp_short_gaps(g.cgm.values)
    return g, t_test0


def load_patient(path):
    df = read_preprocessed(Path(path))
    g, diag = build_grid(df)
    g, t_test0 = split(g)
    pid = Path(path).stem
    return Patient(pid, "HUPA-UCM", "unknown", g, t_test0, diag)


def load_all(preprocessed_dir, pids=None):
    out = []
    for p in sorted(Path(preprocessed_dir).glob("*.csv")):
        if pids and p.stem not in pids:
            continue
        out.append(load_patient(p))
    return out


if __name__ == "__main__":
    import uqgluc.data as D
    ps = load_all(sys.argv[1])
    print(f"{'pid':12s} {'steps':>7s} {'real':>6s} {'pub':>6s} {'basal/d':>8s} {'bolus/d':>8s} {'carb/d':>7s} "
          f"{'o_fit':>6s} {'o_val':>6s} {'o_test':>6s} {'interp_target':>13s}")
    for p in ps:
        o = {s: D.origins(p, s, 36) for s in ("fit", "val", "test")}
        # every origin and every target must be a real reading, never an interpolated one
        bad = 0
        for s, idx in o.items():
            for h in D.HORIZONS:
                bad += int(np.isnan(p.df.cgm.values[idx + h]).sum())
        d = p.diag
        print(f"{p.pid:12s} {d['grid_steps']:7d} {d['real_cgm']:6d} {d['published_cgm']:6d} "
              f"{d['basal_u_per_day']:8.1f} {d['bolus_u_per_day']:8.1f} {d['carb_g_per_day']:7.0f} "
              f"{len(o['fit']):6d} {len(o['val']):6d} {len(o['test']):6d} {bad:13d}")
