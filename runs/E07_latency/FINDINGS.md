# Findings — E07_latency (idle runtime)

Batch-1, one forecast = all stochastic passes / members, one torch thread, 2-vCPU Colab CPU (Xeon 2.20 GHz), measured with nothing else running (second pass, 2026-12-02 04:56 UTC; the first pass was disturbed by notebook cells and is superseded). EKF twin 0.07 ms per update + 12-step forecast (0.008 + 0.062), UKF 0.34 ms, LSTM 0.50 ms, Transformer-MDN 0.53 ms, deep ensemble (M = 5) 2.6 ms, MC-dropout (T = 50) 31.6 ms, BNN (S = 50) 63.5 ms. All are ≥ 4 orders of magnitude below the 5-min CGM sampling period. MC-dropout and BNN cost scales with the number of stochastic passes (E03: T = 10 suffices → ≈ 6 ms). GPU latencies were not re-measured (CPU-only runtime).

