"""
Deep-learning models (PyTorch) for the MF-XAI thesis: LSTM and iTransformer.

Both models read a window of the last `lookback` trading days of the per-day features for one scheme
and predict that scheme's target at the last day of the window.
"""
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from features import FEATURES

SEQ_FEATURES = list(FEATURES)


# ----------------------------------------------------------------------------- data
class Scaler:
    """Standardise features and target with statistics from the training rows only."""
    def fit(self, X, y):
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-8
        self.my, self.sy = float(y.mean()), float(y.std() + 1e-8)
        return self

    def x(self, X):
        return (X - self.mx) / self.sx

    def y(self, y):
        return (y - self.my) / self.sy

    def y_inv(self, y):
        return y * self.sy + self.my


def make_windows(df_cat, target, lookback, row_index):
    """
    Build (N, lookback, F) windows ending at each row in `row_index`.
    df_cat must contain all rows of one category sorted by scheme and date (so windows can reach back
    into earlier periods: inputs are past information, only the target is in the future).
    Rows without a full window are skipped. Returns X, y, kept_index.
    """
    X_all = df_cat[SEQ_FEATURES].to_numpy(np.float32)
    y_all = df_cat[target].to_numpy(np.float32)
    pos = pd.Series(np.arange(len(df_cat)), index=df_cat.index)
    start_of_scheme = df_cat.groupby("scheme_code").cumcount().to_numpy()
    want = pos.reindex(row_index).dropna().astype(int).to_numpy()
    want = want[start_of_scheme[want] >= lookback - 1]
    idx = want[:, None] + np.arange(-lookback + 1, 1)[None, :]
    return X_all[idx], y_all[want], df_cat.index[want]


# ----------------------------------------------------------------------------- models
class LSTMRegressor(nn.Module):
    """Stacked LSTM (Hochreiter & Schmidhuber, 1997) -> last hidden state -> dense head."""
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden // 2, 1))

    def forward(self, x):                 # x: (B, L, F)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class ITransformerRegressor(nn.Module):
    """
    iTransformer (Liu et al., 2024): the whole look-back series of each variable is embedded as ONE token,
    and self-attention runs across variables (not across time steps), so the model learns how the
    features interact. Here the tokens are the per-day features of a scheme; the token outputs are
    averaged and passed to a dense head to give one prediction.
    """
    def __init__(self, n_features, lookback, d_model=64, heads=4, layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(lookback, d_model)              # series of length L -> token
        self.var_id = nn.Parameter(torch.zeros(1, n_features, d_model))  # learnable variable identity
        enc = nn.TransformerEncoderLayer(d_model, heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d_model // 2, 1))

    def forward(self, x):                 # x: (B, L, F)
        tok = self.embed(x.transpose(1, 2)) + self.var_id    # (B, F, d_model)
        h = self.norm(self.encoder(tok))
        return self.head(h.mean(1)).squeeze(-1)


def build_model(name, n_features, lookback, **hp):
    if name == "LSTM":
        return LSTMRegressor(n_features, **hp)
    return ITransformerRegressor(n_features, lookback, **hp)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- training
def train_model(model, Xtr, ytr, Xva, yva, lr=1e-3, batch=256, max_epochs=80, patience=10,
                weight_decay=1e-4, seed=42, verbose=False):
    """Adam + MSE, early stopping on validation loss; returns best model and loss history."""
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    lossf = nn.MSELoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    g = torch.Generator().manual_seed(seed)
    hist, best, best_state, wait = [], np.inf, None, 0
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        tl = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(b)
        tl /= len(perm)
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva_t), yva_t).item()
        sched.step(vl)
        hist.append({"epoch": ep + 1, "train_loss": tl, "val_loss": vl})
        if verbose:
            print(ep + 1, round(tl, 4), round(vl, 4))
        if vl < best - 1e-5:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), time.time() - t0


def predict(model, X, batch=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i:i + batch])).numpy())
    return np.concatenate(out)


class Out2D(nn.Module):
    """Wrap a model so it returns shape (B, 1); SHAP's GradientExplainer expects 2-D outputs."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).unsqueeze(-1)
