"""Probabilistic deep forecasters (PyTorch). Every model outputs a Gaussian MIXTURE per horizon:
w [n,H,K], mu [n,H,K], sd [n,H,K] in mg/dL (K=1 single Gaussian; K=M ensemble; K=T MC samples).
Decisions D14-D18, D28-D31."""
from __future__ import annotations
import math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from . import data as D

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TI, TM = 55.0, 40.0                      # same Hovorka time constants as the twin (D25)


# ----------------------------------------------------------------------------- features (D28)
def _chain(u, tau):
    """Causal 2-compartment response (Hovorka 2004) -> amount still 'on board' (U or g). Uses inputs up to k-1."""
    a1 = a2 = 0.0; out = np.zeros(len(u)); k = math.exp(-D.DT / tau)
    for i in range(len(u)):
        out[i] = a1 + a2
        a2 = a2 * k + a1 * (1 - k); a1 = a1 * k + u[i]
    return out


def features(p):
    d = p.df
    ins_prev = np.r_[0.0, d.insulin.values[:-1]]; carb_prev = np.r_[0.0, d.carbs.values[:-1]]   # inputs before bin t only
    tod = (d.index.hour * 60 + d.index.minute).values / 1440 * 2 * np.pi
    return np.stack([d.cgm_in.values, ins_prev, carb_prev, _chain(d.insulin.values, TI), _chain(d.carbs.values, TM),
                     np.sin(tod), np.cos(tod)], 1).astype(np.float32)


class Scaler:
    def fit(self, F):
        self.m = np.nanmean(F, 0); self.s = np.nanstd(F, 0) + 1e-6
        self.m[5:] = 0; self.s[5:] = 1                   # sin/cos untouched
        return self

    def __call__(self, F):
        return (F - self.m) / self.s


def windows(F, cgm, o, L, horizons=D.HORIZONS):
    X = F[o[:, None] + np.arange(-L + 1, 1)[None, :]]
    last = cgm[o]
    Y = cgm[o[:, None] + np.array(horizons)[None, :]]
    return X, last, Y


# ----------------------------------------------------------------------------- models
class Head(nn.Module):
    def __init__(self, d, H, K):
        super().__init__(); self.H, self.K = H, K
        self.lin = nn.Linear(d, H * K * 3)

    def forward(self, h):
        o = self.lin(h).view(-1, self.H, self.K, 3)
        logit, mu, logsd = o[..., 0], o[..., 1], o[..., 2].clamp(-5, 3)
        return torch.log_softmax(logit, -1), mu, logsd


class LSTMNet(nn.Module):
    def __init__(self, c_in, H, K=1, hidden=64, p_drop=0.0):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hidden, num_layers=2, batch_first=True, dropout=p_drop)
        self.drop = nn.Dropout(p_drop); self.head = Head(hidden, H, K)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(self.drop(h[:, -1]))


class TransformerMDN(nn.Module):
    """Encoder-only Transformer (Vaswani 2017) + mixture density head (Bishop 1994), cf. Gluformer's mixture output."""
    def __init__(self, c_in, H, K=3, L=24, d=64, heads=4, layers=2, p_drop=0.1):
        super().__init__()
        self.inp = nn.Linear(c_in, d); self.pos = nn.Parameter(torch.zeros(1, L, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, p_drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers); self.head = Head(d, H, K)

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos[:, : x.shape[1]])
        return self.head(h[:, -1])


class BayesLinear(nn.Module):
    """Bayes-by-Backprop layer (Blundell et al. 2015): q(w)=N(mu, softplus(rho)^2), prior N(0, prior_sd^2)."""
    def __init__(self, i, o, prior_sd=1.0):
        super().__init__()
        self.w_mu = nn.Parameter(torch.empty(o, i).uniform_(-1 / math.sqrt(i), 1 / math.sqrt(i)))
        self.w_rho = nn.Parameter(torch.full((o, i), -5.0))
        self.b_mu = nn.Parameter(torch.zeros(o)); self.b_rho = nn.Parameter(torch.full((o,), -5.0))
        self.prior_sd = prior_sd

    def sample(self):
        ws, bs = Fn.softplus(self.w_rho), Fn.softplus(self.b_rho)
        self._w = self.w_mu + ws * torch.randn_like(ws); self._b = self.b_mu + bs * torch.randn_like(bs)

    def forward(self, x):
        return Fn.linear(x, self._w, self._b)

    def kl(self):
        kl = 0.0
        for mu, rho in ((self.w_mu, self.w_rho), (self.b_mu, self.b_rho)):
            s = Fn.softplus(rho)
            kl = kl + (torch.log(self.prior_sd / s) + (s ** 2 + mu ** 2) / (2 * self.prior_sd ** 2) - 0.5).sum()
        return kl


class BayesLSTM(nn.Module):
    """LSTM whose weights are all Bayesian; one weight sample per sequence batch (Fortunato et al. 2017)."""
    def __init__(self, c_in, H, hidden=64):
        super().__init__(); self.hd = hidden
        self.ih = BayesLinear(c_in, 4 * hidden); self.hh = BayesLinear(hidden, 4 * hidden)
        self.out = BayesLinear(hidden, H * 2); self.H = H

    def layers(self):
        return (self.ih, self.hh, self.out)

    def forward(self, x):
        for l in self.layers():
            l.sample()
        B, L, _ = x.shape; h = x.new_zeros(B, self.hd); c = x.new_zeros(B, self.hd)
        xi = self.ih(x)
        for t in range(L):
            g = xi[:, t] + self.hh(h)
            i, f, gg, o = g.chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg); h = torch.sigmoid(o) * torch.tanh(c)
        o = self.out(h).view(-1, self.H, 1, 2)
        return torch.zeros_like(o[..., 0]), o[..., 0], o[..., 1].clamp(-5, 3)

    def kl(self):
        return sum(l.kl() for l in self.layers())


# ----------------------------------------------------------------------------- training
def mixture_nll(logw, mu, logsd, y):
    """Exact NLL of a Gaussian mixture, summed over horizons, averaged over samples."""
    y = y[:, :, None]
    lp = logw - logsd - 0.5 * math.log(2 * math.pi) - 0.5 * ((y - mu) / logsd.exp()) ** 2
    return -torch.logsumexp(lp, -1).sum(-1).mean()


def train(model, Xtr, Ytr, Xva, Yva, lr=1e-3, bs=512, max_epochs=100, patience=10, seed=0, bayes=False, log=None):
    """Adam + early stopping on validation NLL (D29). For BNNs the loss is the ELBO with KL / N_train (Blundell 2015)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=DEV)
    xtr, ytr, xva, yva = t(Xtr), t(Ytr), t(Xva), t(Yva)
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(max_epochs):
        model.train(); perm = torch.randperm(len(xtr), device=DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = mixture_nll(*model(xtr[b]), ytr[b])
            if bayes:
                loss = loss + model.kl() / len(xtr)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            if bayes:      # validation NLL of the predictive (MC average), 10 samples
                v = predictive_nll_mc(model, xva, yva, S=10)
            else:
                v = float(np.mean([mixture_nll(*model(xva[i:i + 4096]), yva[i:i + 4096]).item()
                                   for i in range(0, len(xva), 4096)]))
        hist.append(v)
        if v < best - 1e-4:
            best, bad = v, 0; best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model, dict(best_val_nll=best, epochs=len(hist), train_s=time.time() - t0, val_curve=hist)


def predictive_nll_mc(model, x, y, S=10):
    lps = []
    for _ in range(S):
        out = [model(x[i:i + 4096]) for i in range(0, len(x), 4096)]
        logw, mu, logsd = (torch.cat([o[j] for o in out]) for j in range(3))
        yy = y[:, :, None]
        lps.append(torch.logsumexp(logw - logsd - 0.5 * math.log(2 * math.pi) - 0.5 * ((yy - mu) / logsd.exp()) ** 2, -1))
    lp = torch.logsumexp(torch.stack(lps), 0) - math.log(S)
    return float(-lp.sum(-1).mean())


@torch.no_grad()
def predict(model, X, passes=1, train_mode=False, bs=4096):
    """Returns mixture (w, mu, sd) in NORMALISED target units. passes>1 -> components from repeated stochastic passes."""
    model.train() if train_mode else model.eval()
    W, M, S = [], [], []
    for _ in range(passes):
        out = []
        for i in range(0, len(X), bs):
            logw, mu, logsd = model(torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=DEV))
            out.append((logw.exp().cpu().numpy(), mu.cpu().numpy(), logsd.exp().cpu().numpy()))
        W.append(np.concatenate([o[0] for o in out])); M.append(np.concatenate([o[1] for o in out]))
        S.append(np.concatenate([o[2] for o in out]))
    model.eval()
    return np.concatenate(W, -1) / passes, np.concatenate(M, -1), np.concatenate(S, -1)


def to_mgdl(mix, last, sd_g):
    w, mu, sd = mix
    return w, last[:, None, None] + sd_g * mu, sd_g * sd


@torch.no_grad()
def latency_ms(model, x1, passes=1, train_mode=False, device="cpu", reps=50):
    """Batch-1 latency (D23) on the requested device, including all stochastic passes."""
    m = model.to(device); m.train() if train_mode else m.eval()
    x = torch.as_tensor(x1[:1], dtype=torch.float32, device=device)
    for _ in range(3):
        [m(x) for _ in range(passes)]
    if device == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        [m(x) for _ in range(passes)]
    if device == "cuda": torch.cuda.synchronize()
    m.to(DEV).eval()
    return 1e3 * (time.perf_counter() - t0) / reps


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))

