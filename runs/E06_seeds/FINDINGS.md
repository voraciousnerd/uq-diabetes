# Findings — E06_seeds (training-seed variability)

Three extra seeds per DL model (LSTM-Gauss, MC-dropout, BNN, Transformer-MDN; seeds 1–3, partly trained on GPU, partly on CPU) plus the E01 seed. Standard deviation across the 4 seeds of the 60-min test RMSE: LSTM 0.08, MC-dropout 0.08, BNN 0.06, Transformer-MDN 0.14 mg/dL (30 min: 0.04–0.10); 95 % coverage varies by ≤ 0.02 (Transformer 0.936–0.956). Consequences: differences between model families of ≥ 0.5 mg/dL (e.g. BNN vs LSTM/MC-dropout) and between DL and twins (4–5 mg/dL) are far above seed noise; differences of ≈ 0.1 mg/dL are not. Values: `06_metrics_overall.csv`; figure in the report (`report/report.pdf`).

