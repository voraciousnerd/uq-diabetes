"""Probabilistic neural forecasters (PyTorch)."""
from __future__ import annotations
import numpy as np, pandas as pd
from .data import DT, HORIZONS


# =============================================================================
# 4. Neural networks (PyTorch)
# =============================================================================
def make_scaler(df_train):
    return dict(ins=float(np.std(df_train["ins_eff"]) + 1e-6),
                carb=float(np.std(df_train["carb_eff"]) + 1e-6))


def dnn_windows(df, origins, scaler, L=12, horizons=HORIZONS, future=True):
    """
    (n, L[+Hm], 6) sequences. Channels: cgm_n, is_future, ins_eff_n, carb_eff_n, sin(tod), cos(tod).
    With future=True the DNN also sees the *logged future inputs* (same information the filters get).
    """
    Hm = max(horizons)
    tod = (df.index.hour * 60 + df.index.minute).values / 1440.0 * 2 * np.pi
    feat = np.stack([np.nan_to_num((df["cgm"].values - 140.0) / 50.0), np.zeros(len(df)),
                     df["ins_eff"].values / scaler["ins"], df["carb_eff"].values / scaler["carb"],
                     np.sin(tod), np.cos(tod)], 1).astype(np.float32)
    rel = np.arange(-L + 1, (Hm + 1) if future else 1)
    X = feat[origins[:, None] + rel[None, :]]
    if future:
        X[:, L:, 0] = 0.0
        X[:, L:, 1] = 1.0
    return X


def _torch():
    import torch
    return torch


def _make_net(d_in, n_out, hidden, p_drop, L_past):
    torch = _torch(); nn = torch.nn

    class HeteroLSTM(nn.Module):
        """Mean + log-variance head; mean is a residual on the last observed CGM."""
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(d_in, hidden, batch_first=True)
            self.drop = nn.Dropout(p_drop)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p_drop),
                                      nn.Linear(hidden, 2 * n_out))

        def forward(self, x):
            h, _ = self.rnn(x)
            out = self.head(self.drop(h[:, -1]))
            mu, logv = out.chunk(2, -1)
            return x[:, L_past - 1, 0:1] + mu, logv.clamp(-7, 5)
    return HeteroLSTM()


def train_net(Xtr, Ytr, Xva, Yva, L_past=12, hidden=64, p_drop=0.1, epochs=20, lr=2e-3,
              bs=256, patience=4, seed=0, verbose=False):
    """Heteroscedastic Gaussian NLL, early stopping on validation NLL. Y in mg/dL."""
    torch = _torch()
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = _make_net(Xtr.shape[-1], Ytr.shape[1], hidden, p_drop, L_past).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    xtr, ytr = f(Xtr), f((Ytr - 140.0) / 50.0)
    xva, yva = f(Xva), f((Yva - 140.0) / 50.0)
    nll = lambda mu, lv, y: (0.5 * (lv + (y - mu) ** 2 / lv.exp())).mean()
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            mu, lv = net(xtr[b])
            loss = nll(mu, lv, ytr[b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nll(*net(xva), yva).item()
        if verbose:
            print(f"    ep {ep:02d} val NLL {v:.4f}")
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net


def predict_net(net, X, mc=0, bs=2048):
    """
    Returns mu, var (mg/dL), plus epistemic / aleatoric parts of the variance.
    mc=0 : deterministic pass (aleatoric only).  mc>0: MC dropout with `mc` stochastic passes.
    """
    torch = _torch()
    dev = next(net.parameters()).device
    net.train() if mc else net.eval()
    passes = max(mc, 1)
    mus, vars_ = [], []
    with torch.no_grad():
        for _ in range(passes):
            m_, v_ = [], []
            for i in range(0, len(X), bs):
                mu, lv = net(torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=dev))
                m_.append(mu.cpu().numpy()); v_.append(lv.exp().cpu().numpy())
            mus.append(np.concatenate(m_) * 50 + 140); vars_.append(np.concatenate(v_) * 2500)
    net.eval()
    return combine(np.stack(mus), np.stack(vars_))


def combine(mus, vars_):
    """Mixture of Gaussians moments: mean of means; var = E[sigma^2] + Var[mu]."""
    mu = mus.mean(0)
    ale = vars_.mean(0)
    epi = mus.var(0)
    return mu, ale + epi, epi, ale


def ensemble_predict(nets, X, mc=0):
    outs = [predict_net(n, X, mc) for n in nets]
    # each net's own (mu, var) is one mixture component
    return combine(np.stack([o[0] for o in outs]), np.stack([o[1] for o in outs]))



def nn_latency(net_or_nets, X, mc=0, n_rep=200):
    """Single-sample (batch=1) inference latency in ms, as a real-time controller would call it."""
    import time
    nets = net_or_nets if isinstance(net_or_nets, (list, tuple)) else [net_or_nets]
    x = X[:1]
    for _ in range(5):                                    # warm-up
        [predict_net(n, x, mc) for n in nets]
    t0 = time.perf_counter()
    for _ in range(n_rep):
        [predict_net(n, x, mc) for n in nets]
    return 1e3 * (time.perf_counter() - t0) / n_rep


def n_params(net_or_nets):
    nets = net_or_nets if isinstance(net_or_nets, (list, tuple)) else [net_or_nets]
    return int(sum(p.numel() for n in nets for p in n.parameters()))
