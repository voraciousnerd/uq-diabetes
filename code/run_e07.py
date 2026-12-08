"""E07 — clean real-time cost on an IDLE runtime (RQ5, D23). Run only when no other job is running.
DL: batch-1 latency, median of 300 calls, CPU (torch threads as configured) and GPU, all stochastic passes / members.
Twins: per-step filter cost and per-forecast (12-step) cost with the E01 v2 parameters, median over patients.
Usage: python run_e07.py <data_dir> <runs_root>"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.dl as M, uqgluc.twin as T

DATA, ROOT = Path(sys.argv[1]), Path(sys.argv[2]); OUT = ROOT / "E07_latency"; OUT.mkdir(parents=True, exist_ok=True)
L = json.load(open(ROOT / "E01_baseline/dl/L_selection.json"))["selected"]; C, H = 7, len(D.HORIZONS)
x = np.random.default_rng(0).standard_normal((1, L, C)).astype(np.float32)
W = ROOT / "E03_sensitivity/dl/weights"

def med_latency(models, passes, train_mode, device, reps=300):
    ms = [m.to(device) for m in models]
    for m in ms: m.train() if train_mode else m.eval()
    xx = torch.as_tensor(x, device=device); ts = []
    with torch.no_grad():
        for r in range(reps + 10):
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            for m in ms:
                for _ in range(passes): m(xx)
            if device == "cuda": torch.cuda.synchronize()
            if r >= 10: ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))

def load(ctor, key):
    m = ctor(); m.load_state_dict(torch.load(W / f"{key}.pt", map_location="cpu")); return m

specs = {"LSTM-Gauss": ([load(lambda: M.LSTMNet(C, H), "lstm_s0")], 1, False),
         "DeepEnsemble (M=5)": ([load(lambda: M.LSTMNet(C, H), f"lstm_s{s}") for s in range(5)], 1, False),
         "MC-Dropout (T=50)": ([load(lambda: M.LSTMNet(C, H, p_drop=0.2), "mc_s100")], 50, True),
         "Transformer-MDN (K=3)": ([load(lambda: M.TransformerMDN(C, H, K=3, L=L), "tfm_K3_s300")], 1, False)}
bnn_w = ROOT / "E06_seeds/dl/weights/bnn_s1201.pt"
if bnn_w.exists():
    m = M.BayesLSTM(C, H); m.load_state_dict(torch.load(bnn_w, map_location="cpu")); specs["BNN-BBB (S=50)"] = ([m], 50, False)
rows = []
for name, (ms, passes, tm) in specs.items():
    rows.append(dict(model=name, n_params=sum(M.n_params(m) for m in ms), torch_threads=torch.get_num_threads(),
                     cpu_ms=med_latency(ms, passes, tm, "cpu"),
                     gpu_ms=med_latency(ms, passes, tm, "cuda") if torch.cuda.is_available() else None))
    print(rows[-1], flush=True)

P = D.load_all(DATA); tw = []
for p in P:
    j = json.load(open(ROOT / f"E01_baseline/twin/{p.pid}.json")); d = p.df
    u_ref = j["u_ref"]; z = d.cgm.values.astype(float); ui = d.insulin.values - u_ref * D.DT / 60; uc = d.carbs.values.astype(float)
    bd = (d.basal_rate.values - u_ref) * D.DT / 60; o = np.flatnonzero(~np.isnan(z))[:-12][:2000]
    for kind, name in ((0, "EKF"), (1, "UKF")):
        th, Q, R = T.unpack(np.array(j[name]["theta"])); x0, P0 = T.init_state(z)
        T.run_filter(kind, z[:500], ui[:500], uc[:500], bd[:500], th, Q, R, x0, P0, o[:0], 12, False, False)   # warm (compiled)
        t0 = time.perf_counter(); T.run_filter(kind, z, ui, uc, bd, th, Q, R, x0, P0, o[:0], 12, False, False); t_step = time.perf_counter() - t0
        t0 = time.perf_counter(); T.run_filter(kind, z, ui, uc, bd, th, Q, R, x0, P0, o, 12, False, False); t_all = time.perf_counter() - t0
        tw.append(dict(model=name, pid=p.pid, step_ms=1e3 * t_step / len(z), forecast_ms=1e3 * (t_all - t_step) / len(o)))
tw = pd.DataFrame(tw)
for name, g in tw.groupby("model"):
    rows.append(dict(model=f"{name} (twin)", n_params=9, torch_threads=None, cpu_ms=float((g.step_ms + g.forecast_ms).median()),
                     gpu_ms=None, step_ms=float(g.step_ms.median()), forecast_ms=float(g.forecast_ms.median())))
pd.DataFrame(rows).to_csv(OUT / "07_latency.csv", index=False); tw.to_csv(OUT / "07_twin_latency_per_patient.csv", index=False)
print(pd.DataFrame(rows).to_string()); print("DONE")

