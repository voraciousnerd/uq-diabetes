"""Cross-experiment SUMMARY.md (MyDrive/uq-diabetes/SUMMARY.md): auto-generated tables from the CSVs of E01-E07
+ the hand-written interpretation kept in SUMMARY_TEXT.md (same folder). Usage: python make_summary.py <drive_root>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(sys.argv[1]); R = ROOT / "runs"
md = lambda df, fl=".3g": df.to_markdown(index=False, floatfmt=fl)
out = ["# Summary — Uncertainty estimation for T1D glucose prediction: digital twins vs probabilistic deep learning (OhioT1DM, AZT1D)", "",
       "Auto-generated tables (this section) + interpretation (`SUMMARY_TEXT.md`, written by hand from the per-experiment `FINDINGS.md`). "
       "Every number below is read from a CSV in `runs/`. Unless stated otherwise: OhioT1DM, 12 patients, official test files, identical forecast origins for all models.", ""]
if (ROOT / "SUMMARY_TEXT.md").exists(): out += [(ROOT / "SUMMARY_TEXT.md").read_text(encoding="utf-8"), ""]

# ---- E01 headline
o = pd.read_csv(R / "E01_baseline/06_metrics_overall.csv"); o = o[o.variant == "native"]
rows = []
for n in ["Persistence", "EKF", "UKF", "LSTM-Gauss", "MC-Dropout", "DeepEnsemble", "BNN-BBB", "Transformer-MDN"]:
    r = {"model": n}
    for hm in (30, 60):
        g = o[(o.model == n) & (o.horizon_min == hm)].iloc[0]
        r.update({f"RMSE {hm}": g.RMSE, f"CRPS {hm}": g.CRPS, f"NLL {hm}": g.NLL, f"PICP95 {hm}": g.PICP95, f"CalErr {hm}": g.CalErr_MAE})
    rows.append(r)
out += ["## E01 — headline (native distributions; twin v3)", "", md(pd.DataFrame(rows), ".3g"), ""]
hs = pd.read_csv(R / "E01_baseline/06h_hypo_summary.csv"); hs60 = hs[hs.horizon_min == 60]
out += ["## E01 — hypoglycaemia (targets < 70 mg/dL, 60 min; patient-level bootstrap CIs)", "",
        md(hs60.assign(**{"PICP95<70 [CI]": hs60.apply(lambda r: f"{r.PICP95_lt70:.2f} [{r.PICP95_lt70_lo:.2f},{r.PICP95_lt70_hi:.2f}]", axis=1),
                          "Brier [CI]": hs60.apply(lambda r: f"{r.Brier:.4f} [{r.Brier_lo:.4f},{r.Brier_hi:.4f}]", axis=1)})
           [["model", "n_lt70", "PICP95<70 [CI]", "RMSE_lt70", "Brier [CI]", "AUROC", "sens_at_p50", "false_alarm_rate_at_p50", "PPV_at_p50"]]), ""]

# ---- E06 seed variability
p6 = R / "E06_seeds/06_metrics_overall.csv"
if p6.exists():
    s = pd.read_csv(p6); s = s[s.variant == "native"]
    base = lambda m: m.split("-seed")[0]
    s = s.assign(base=s.model.map(base), seed=s.model.str.extract(r"seed(\d)")[0])
    s = s[s.seed.notna()]
    e1 = o.set_index(["model", "horizon_min"])
    tab = []
    for b in ["LSTM-Gauss", "MC-Dropout", "BNN-BBB", "Transformer-MDN"]:
        for hm in (30, 60):
            g = s[(s.base == b) & (s.horizon_min == hm)]
            vals = list(g.RMSE) + [e1.loc[(b, hm)].RMSE]; cr = list(g.CRPS) + [e1.loc[(b, hm)].CRPS]; nl = list(g.NLL) + [e1.loc[(b, hm)].NLL]
            pc = list(g.PICP95) + [e1.loc[(b, hm)].PICP95]
            tab.append({"model": b, "horizon": hm, "n seeds (incl. E01)": len(vals), "RMSE mean": np.mean(vals), "RMSE sd": np.std(vals, ddof=1), "RMSE range": f"{min(vals):.2f}–{max(vals):.2f}",
                        "CRPS sd": np.std(cr, ddof=1), "NLL sd": np.std(nl, ddof=1), "PICP95 range": f"{min(pc):.3f}–{max(pc):.3f}"})
    out += ["## E06 — training-seed variability of the DL models (E01 seed + E06 seeds)", "", md(pd.DataFrame(tab), ".3f"), ""]

# ---- E07 latency
p7 = R / "E07_latency/07_latency.csv"
if p7.exists():
    out += ["## E07 — real-time cost (batch-1, one forecast = all passes/members; idle 2-vCPU Colab CPU, single torch thread)", "",
            md(pd.read_csv(p7)[["model", "n_params", "cpu_ms", "step_ms", "forecast_ms"]], ".3g"), "",
            "The CGM cycle is 5 min = 300 000 ms; all models are several orders of magnitude below it. Twin: `step_ms` = one filter predict+update, `forecast_ms` = one 12-step forecast.", ""]

# ---- experiment index
idx = [("E01_baseline", "REPORT.md"), ("E02_future_inputs", "FINDINGS.md"), ("E03_sensitivity", "FINDINGS.md"), ("E04_conformal", "FINDINGS.md"),
       ("E05_twin_onestep", "FINDINGS.md"), ("E06_seeds", "06_metrics_overall.csv"), ("E07_latency", "07_latency.csv"),
       ("E08_hypo_safety", "FINDINGS.md"), ("E09_little_data", "FINDINGS.md"), ("E10_difficult_conditions", "FINDINGS.md"), ("E11_azt1d", "FINDINGS.md")]
out += ["## Where everything is", "", md(pd.DataFrame([dict(experiment=e, main_file=f"runs/{e}/{f}", exists=(R / e / f).exists()) for e, f in idx])), "",
        "Top level: `DECISIONS.md` (D1–D57, each with its justification and verification status), `EXPERIMENTS.md` (registry), `uq_t1d_pipeline.ipynb` (the run notebook), `code/` (single copy of all code), `runs/PIPELINE_v3.log` (timestamps of every automated step), `HANDOFF.md` (state after the first runtime loss; superseded by this summary).", ""]
(ROOT / "SUMMARY.md").write_text("\n".join(out), encoding="utf-8"); print("SUMMARY.md written,", len(out), "blocks")
