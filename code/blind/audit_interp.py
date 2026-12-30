"""E20 audit: is the 5-minute glucose of HUPA-UCM's Preprocessed files linear interpolation of a 15-minute series,
and if so which rows are the real readings?

Usage: python audit_interp.py <preprocessed_dir>
"""
import sys, csv, glob, os
from datetime import datetime
import numpy as np


def load(path):
    """time and glucose from one Preprocessed file (semicolon-separated, latin-1, ISO timestamps)."""
    with open(path, newline='', encoding='latin-1') as fh:
        rows = list(csv.reader(fh, delimiter=';'))
    hdr = rows[0]
    gi, ti = hdr.index('glucose'), hdr.index('time')
    t, g = [], []
    for r in rows[1:]:
        if len(r) <= gi:
            continue
        t.append(datetime.fromisoformat(r[ti]))
        try:
            g.append(float(r[gi]))
        except ValueError:
            g.append(np.nan)
    return np.array(t), np.array(g, float)


def phase_report(g):
    """For each phase p, treat indices i == p (mod 3) as real and test whether the two points between each
    consecutive pair of real points equal the linear interpolation of that pair. Returns the best phase."""
    n = len(g); best = None
    for p in range(3):
        anchors = np.arange(p, n, 3)
        ok = tot = 0
        for a, b in zip(anchors[:-1], anchors[1:]):
            if b - a != 3 or not (np.isfinite(g[a]) and np.isfinite(g[b])):
                continue
            for k in (1, 2):
                v = g[a + k]
                if np.isfinite(v):
                    tot += 1
                    ok += abs(v - (g[a] + (g[b] - g[a]) * k / 3.0)) < 1e-6
        frac = ok / tot if tot else float('nan')
        if best is None or (tot and frac > best[1]):
            best = (p, frac, tot)
    return best


def main(d):
    print(f"{'patient':12s} {'rows':>7s} {'step_s':>7s} {'interp_frac':>11s} {'int_all':>8s} {'int_m15':>8s} {'n_m15':>7s} {'anchor%15':>10s}")
    for path in sorted(glob.glob(os.path.join(d, '*.csv'))):
        name = os.path.basename(path).replace('.csv', '')
        try:
            t, g = load(path)
        except Exception as e:
            print(f"{name:12s} UNREADABLE {type(e).__name__}: {e}")
            continue
        if len(g) < 10:
            print(f"{name:12s} {len(g):7d} (too short)")
            continue
        steps = np.array([(t[i + 1] - t[i]).total_seconds() for i in range(min(len(t) - 1, 2000))])
        mode = int(np.bincount(steps.astype(int)).argmax())
        p, frac, _ = phase_report(g)
        fin = np.isfinite(g)
        m15 = np.array([x.minute % 15 == 0 for x in t]) & fin
        int_all = float(np.mean(np.abs(g[fin] - np.round(g[fin])) < 1e-9)) if fin.sum() else float('nan')
        int_m15 = float(np.mean(np.abs(g[m15] - np.round(g[m15])) < 1e-9)) if m15.sum() else float('nan')
        anch = sorted({int(t[i].minute % 15) for i in range(p, min(len(t), 300), 3)})
        print(f"{name:12s} {len(g):7d} {mode:7d} {frac:11.3f} {int_all:8.3f} {int_m15:8.3f} {int(m15.sum()):7d} {anch!s:>10s}")


if __name__ == "__main__":
    main(sys.argv[1])
