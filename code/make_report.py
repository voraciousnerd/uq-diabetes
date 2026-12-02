"""Build runs/<run>/REPORT.md from the saved CSV/JSON artefacts (+ FINDINGS.md written after inspecting them).
Designed for E01 (the full comparison); cross-experiment results go to MyDrive/uq-diabetes/SUMMARY.md.
Usage: python make_report.py <run_dir>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

RUN = Path(sys.argv[1]); R = []
md = lambda df, fl=".3g": df.to_markdown(index=False, floatfmt=fl)
env = json.load(open(RUN / "environment.json"))
R += [f"# Report — {RUN.name}", "",
      f"Generated from the artefacts in `runs/{RUN.name}/`. Decisions referenced as Dxx are in `DECISIONS.md`.", "",
      f"**Environment (runtime of the twin fits and evaluation):** GPU {env.get('gpu')}, {env.get('cpu_count')} vCPU ({env.get('cpu','').split(':')[-1].strip()}), "
      f"{env.get('ram_gb')} GB RAM, Python {env.get('python')}, torch {env.get('torch')}. The DL models were trained earlier on a GPU runtime "
      f"(see the execution log at the end).", ""]
if (RUN / "FINDINGS.md").exists():
    R += [(RUN / "FINDINGS.md").read_text(encoding="utf-8"), ""]

a = pd.read_csv(RUN / "01_data_audit.csv")
R += ["## 1. Data audit", "", md(a[["pid", "cohort", "train_days", "test_days", "train_cgm", "paper_train", "test_cgm", "paper_test",
                                     "scored_test", "cgm_missing_pct", "gaps_gt30min", "jumps_gt40", "mean", "cv_pct", "tbr54", "tbr70",
                                     "tir", "tdd_U", "meals_per_day"]], ".1f"), "", "![](figures/01_example_days.png)", ""]

ov = pd.read_csv(RUN / "06_metrics_overall.csv")
cols = ["model", "RMSE", "MAE", "MARD", "EGA_A", "EGA_DE", "NLL", "CRPS", "CalErr_MAE", "PICP50", "PICP80", "PICP95", "MPIW95", "IS95"]
for hm in sorted(ov.horizon_min.unique()):
    g = ov[ov.horizon_min == hm]
    R += [f"## 2.{int(hm)//30} Results, {hm}-min horizon (all test origins pooled, n = {int(g.n.iloc[0])})", "",
          "Native predictive distributions:", "", md(g[g.variant == "native"][cols]), "",
          "Interval-only metrics after conformal recalibration (split CP / ACI):", "",
          md(g[g.variant != "native"][["model", "PICP50", "PICP80", "PICP95", "MPIW80", "MPIW95", "IS80", "IS95"]]), ""]
R += ["![](figures/06_reliability.png)", "", "![](figures/06_coverage_width.png)", ""]

ci = pd.read_csv(RUN / "06_bootstrap_ci.csv")
ci["value"] = ci.apply(lambda r: f"{r['mean']:.3g} [{r.ci_lo:.3g}, {r.ci_hi:.3g}]", axis=1)
for hm in sorted(ci.horizon_min.unique()):
    piv = ci[(ci.horizon_min == hm) & ~ci.model.str.contains(r"\+")].pivot(index="model", columns="metric", values="value").reset_index()
    R += [f"## 3. Patient-level means with 95% bootstrap CI, {hm} min (D22)", "", md(piv), ""]
w = pd.read_csv(RUN / "06_wilcoxon.csv")
R += ["## 4. Paired Wilcoxon signed-rank tests over the 12 patients (selected pairs, D22)", "",
      md(w[(w.p_value < 0.05)].sort_values(["horizon_min", "metric", "p_value"]).head(60), ".3g"), "",
      "(`a_better_in` = number of patients for which model_a has the lower value; full table in 06_wilcoxon.csv)", ""]

st = pd.read_csv(RUN / "06_metrics_by_stratum.csv")
for hm in sorted(st.horizon_min.unique()):
    g = st[(st.horizon_min == hm) & (st.variant == "native")]
    R += [f"## 5. By glycaemic range (D10), {hm} min — RMSE / PICP95 / n", "",
          md(g.pivot(index="model", columns="stratum", values="RMSE").reset_index(), ".1f"), "",
          md(g.pivot(index="model", columns="stratum", values="PICP95").reset_index(), ".2f"), "",
          md(g.pivot(index="model", columns="stratum", values="n").reset_index(), ".0f"), ""]
R += ["![](figures/06_coverage_by_stratum.png)", ""]

if (RUN / "06h_hypo_summary.csv").exists():
    hs = pd.read_csv(RUN / "06h_hypo_summary.csv")
    hs["PICP95 (<70) [95% CI]"] = hs.apply(lambda r: f"{r.PICP95_lt70:.2f} [{r.PICP95_lt70_lo:.2f}, {r.PICP95_lt70_hi:.2f}]", axis=1)
    hs["Brier [95% CI]"] = hs.apply(lambda r: f"{r.Brier:.4f} [{r.Brier_lo:.4f}, {r.Brier_hi:.4f}]", axis=1)
    hp = pd.read_csv(RUN / "06h_hypo_per_patient.csv")
    R += ["## 5h. Hypoglycaemia (targets < 70 mg/dL) and hypo-risk forecasting", "",
          "Coverage/RMSE among targets < 70 mg/dL; hypo risk p = P(G(t+h) < 70) from each predictive distribution, scored with the "
          "Brier score (proper), AUROC, and sensitivity / false-alarm rate / PPV of an alarm at p ≥ 0.5. CIs: patient-level bootstrap (D22).", ""]
    for hm in sorted(hs.horizon_min.unique()):
        g = hs[hs.horizon_min == hm]
        R += [f"**{hm} min** (n = {int(g.n_lt70.iloc[0])} hypo targets from {int(g.n_patients_with_hypo.iloc[0])} patients)", "",
              md(g[["model", "PICP95 (<70) [95% CI]", "RMSE_lt70", "Brier [95% CI]", "AUROC", "sens_at_p50", "false_alarm_rate_at_p50", "PPV_at_p50"]]), ""]
    g = hp[hp.horizon_min == 60]
    R += ["Per patient, 60 min: number of hypo targets and 95% coverage among them", "",
          md(g.drop_duplicates("pid")[["pid", "n", "n_lt54", "n_lt70"]], ".0f"), "",
          md(g.pivot(index="pid", columns="model", values="PICP95_lt70").reset_index(), ".2f"), ""]

pp = pd.read_csv(RUN / "06_metrics_per_patient.csv")
for hm in sorted(pp.horizon_min.unique()):
    g = pp[(pp.horizon_min == hm) & (pp.variant == "native")]
    R += [f"## 6. Per patient, {hm} min — RMSE and CRPS", "", md(g.pivot(index="pid", columns="model", values="RMSE").reset_index(), ".1f"), "",
          md(g.pivot(index="pid", columns="model", values="CRPS").reset_index(), ".1f"), ""]

c = pd.read_csv(RUN / "06_cost.csv")
R += ["## 7. Computational cost (D23)", "", md(c.groupby("model").mean(numeric_only=True).reset_index(), ".3g"), "",
      "Twin: `train_s` = per-patient identification time (2 vCPU shared by two parallel fits); `step_ms` = one filter predict+update; "
      "`forecast_ms` = one 12-step forecast. DL: `train_s` on the GPU runtime for the global model; latency = batch-1, all stochastic passes/members. "
      "Clean idle-runtime latencies are in E07.", ""]
tw = []
for f in sorted((RUN / "twin").glob("*.json")) if (RUN / "06_twin_innovations.csv").exists() else []:
    j = json.load(open(f))
    for n in ("EKF", "UKF"):
        if n not in j: continue
        tw.append(dict(pid=j["pid"], model=n, version=j.get("twin_version", "v2"), obj_end=j[n].get("obj_end"), penalty=j[n].get("penalty"),
                       nfev=j[n].get("nfev"), p1=j[n]["p1"], SI=j[n]["SI"], c=j[n]["c"], Gb=j[n]["Gb"], R=j[n]["R"], qG=j[n]["qG"],
                       qQ=j[n]["qQ"], qb=j[n]["qb"]))
if tw:
    inn = pd.read_csv(RUN / "06_twin_innovations.csv")
    R += ["## 8. Digital-twin parameters and filter health", "", md(pd.DataFrame(tw), ".3g"), "",
          "Standardised innovations on the test split (ideal: mean 0, sd 1, white):", "", md(inn, ".3g"), ""]
if (RUN / "dl/L_selection.json").exists():
    dl = json.load(open(RUN / "dl/models.json")); sel = json.load(open(RUN / "dl/L_selection.json"))
    R += ["## 9. Deep-learning training summary", "", f"History length selection (val NLL, D30): {sel['val_nll']} → **L = {sel['selected']} steps**.", "",
          md(pd.DataFrame([dict(model=k, epochs=str(v.get("epochs")), best_val_nll=str(v.get("best_val_nll"))[:60], n_params=v["n_params"],
                                train_s=v["train_s"]) for k, v in dl.items()]), ".3g"), "", "![](figures/06_example_forecasts.png)", ""]
V2 = RUN / "archive_twin_v2" / "eval"
if (V2 / "06_metrics_overall.csv").exists() and (RUN / "twin").exists():
    o2, s2 = pd.read_csv(V2 / "06_metrics_overall.csv"), pd.read_csv(V2 / "06_metrics_by_stratum.csv")
    cmp = []
    for ver, o, s in (("v2 (ML)", o2, s2), ("v3 (MAP)", ov, st)):
        for n in ("EKF", "UKF"):
            for hm in (30, 60):
                r = o[(o.model == n) & (o.horizon_min == hm)]
                if len(r) == 0: continue
                r = r.iloc[0]; h54 = s[(s.model == n) & (s.horizon_min == hm) & (s.stratum == "<54")]
                cmp.append(dict(twin=ver, model=n, horizon_min=hm, RMSE=r.RMSE, CRPS=r.CRPS, NLL=r.NLL, PICP95=r.PICP95, MPIW95=r.MPIW95,
                                PICP95_lt54=h54.PICP95.iloc[0] if len(h54) else np.nan, RMSE_lt54=h54.RMSE.iloc[0] if len(h54) else np.nan))
    R += ["## 10. Twin identification: unconstrained ML (v2) vs MAP with population priors (v3, D38–D39)", "",
          "Same filters, data and origins; only the identification differs. v2 outputs are kept in `archive_twin_v2/`.", "",
          md(pd.DataFrame(cmp)), ""]
if (RUN / "EXECUTION_LOG.md").exists():
    R += [(RUN / "EXECUTION_LOG.md").read_text(encoding="utf-8")]
(RUN / "REPORT.md").write_text("\n".join(R), encoding="utf-8")
print("REPORT.md written:", len(R), "blocks")
