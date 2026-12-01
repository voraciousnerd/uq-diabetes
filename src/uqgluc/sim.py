"""Synthetic OhioT1DM-format data for smoke tests."""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from .data import DT, TSF


# =============================================================================
# 6. Synthetic OhioT1DM-format data (smoke tests only; NOT a substitute for real data)
# =============================================================================
def simulate_ohio_like(out_dir, n_patients=3, days_train=14, days_test=6, seed=0):
    """
    Writes {pid}-ws-training.xml / -testing.xml with the OhioT1DM schema, generated from a
    Bergman-type simulator with unannounced carb error, sensor bias and CGM gaps.
    NOTE: this is close to the EKF's own model, so EKF results here are optimistic by construction.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fmt = lambda t: t.strftime(TSF)
    for k in range(n_patients):
        rng = np.random.default_rng(seed + k)
        pid = str(900 + k)
        days = days_train + days_test
        n = days * 1440
        p1, p2, p3 = 0.006, 0.02, rng.uniform(1.2, 1.8) * 1e-4
        ti, tm, c, Gb = 55.0, 40.0, 5.5, rng.uniform(110, 140)
        basal, icr = rng.uniform(0.6, 1.0), rng.uniform(8, 12)
        t0 = pd.Timestamp("2027-01-01 00:00:00")
        u_ins, u_carb = np.zeros(n), np.zeros(n)
        meals, boluses = [], []
        for d in range(days):
            for mh, lo, hi in [(7.5, 30, 60), (12.5, 40, 80), (19.0, 40, 90), (16.0, 10, 25)]:
                if mh == 16.0 and rng.random() < 0.5:
                    continue
                m = int(d * 1440 + (mh + rng.normal(0, 0.6)) * 60)
                if not 0 < m < n - 400:
                    continue
                announced = rng.uniform(lo, hi)
                actual = announced * rng.uniform(0.7, 1.3)
                dose = round(announced / icr * rng.uniform(0.8, 1.15), 1)
                u_carb[m] += actual; u_ins[m] += dose
                meals.append((t0 + pd.Timedelta(minutes=m), announced))
                boluses.append((t0 + pd.Timedelta(minutes=m), dose))
        G, X, Isc, Ip, D1, D2 = Gb, 0.0, 0.0, 0.0, 0.0, 0.0
        b = 0.0
        cgm = np.full(n // DT, np.nan)
        for m in range(n):
            dG = -p1 * (G - Gb) - X * G + c * D2 / tm
            dX = -p2 * X + p3 * Ip
            dIsc = -Isc / ti + u_ins[m]; dIp = (Isc - Ip) / ti
            dD1 = -D1 / tm + u_carb[m]; dD2 = (D1 - D2) / tm
            G = float(np.clip(G + dG + rng.normal(0, 0.25), 40, 400))
            X += dX; Isc += dIsc; Ip += dIp; D1 += dD1; D2 += dD2
            b = 0.995 * b + rng.normal(0, 0.25)
            if m % DT == 0:
                cgm[m // DT] = G + b + rng.normal(0, 3.0)
        gaps = rng.integers(0, len(cgm) - 60, 8)
        for g in gaps:
            cgm[g:g + rng.integers(3, 40)] = np.nan
        for part, (a, z_) in {"training": (0, days_train * 288), "testing": (days_train * 288, len(cgm))}.items():
            lines = [f'<patient id="{pid}" weight="80" insulin_type="Humalog">', "<glucose_level>"]
            for i in range(a, z_):
                if not np.isnan(cgm[i]):
                    lines.append(f'<event ts="{fmt(t0 + pd.Timedelta(minutes=DT * i))}" value="{int(round(cgm[i]))}"/>')
            lines += ["</glucose_level>", "<basal>",
                      f'<event ts="{fmt(t0 + pd.Timedelta(minutes=DT * a))}" value="{basal:.2f}"/>',
                      "</basal>", "<temp_basal>", "</temp_basal>", "<bolus>"]
            for ts, dose in boluses:
                if t0 + pd.Timedelta(minutes=DT * a) <= ts < t0 + pd.Timedelta(minutes=DT * z_):
                    lines.append(f'<event ts_begin="{fmt(ts)}" ts_end="{fmt(ts)}" type="normal" dose="{dose}"/>')
            lines += ["</bolus>", "<meal>"]
            for ts, cb in meals:
                if t0 + pd.Timedelta(minutes=DT * a) <= ts < t0 + pd.Timedelta(minutes=DT * z_):
                    lines.append(f'<event ts="{fmt(ts)}" type="Lunch" carbs="{cb:.0f}"/>')
            lines += ["</meal>", "</patient>"]
            (out / f"{pid}-ws-{part}.xml").write_text("\n".join(lines))
    return out
