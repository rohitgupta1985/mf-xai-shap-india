"""
Cross-fund ("multi-series") iTransformer, as described in the research proposal.

For one fund category with S schemes, the input on date t is the last L days of every scheme's
daily-return history. Following Liu et al. (2024), each scheme's whole history becomes ONE token,
so self-attention runs across the S schemes and can learn how funds in the category move together.
Each output token is projected to that scheme's forecast, so all S schemes are predicted at once.

Per scheme, two channels are embedded together: the standardised daily return and its absolute
value (the absolute return carries the "how bumpy" information that volatility depends on).
"""
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class ITransformerMS(nn.Module):
    def __init__(self, n_series, lookback, channels=2, d_model=64, heads=4, layers=2, d_ff=128, dropout=0.3):
        super().__init__()
        self.embed = nn.Linear(lookback * channels, d_model)          # whole history -> one token
        self.series_id = nn.Parameter(torch.zeros(1, n_series, d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)                              # token -> that scheme's forecast

    def forward(self, x):                    # x: (B, L, S, C)
        B, L, S, C = x.shape
        tok = self.embed(x.permute(0, 2, 1, 3).reshape(B, S, L * C)) + self.series_id
        return self.head(self.norm(self.encoder(tok))).squeeze(-1)    # (B, S)


class CategoryPanel:
    """
    Date x scheme panel for one category. Inputs are standardised per scheme and targets are
    standardised per scheme, both with training-period statistics only.
    """
    def __init__(self, feat_df, category, target, train_dates):
        d = feat_df[feat_df.category == category]
        self.R = d.pivot(index="nav_date", columns="scheme_code", values="ret_1d").sort_index()
        self.Y = d.pivot(index="nav_date", columns="scheme_code", values=target).reindex(self.R.index)
        self.schemes = list(self.R.columns)
        self.dates = self.R.index
        trm = self.dates.isin(list(train_dates))
        self.mu, self.sd = self.R[trm].mean(), self.R[trm].std()
        Z = ((self.R - self.mu) / self.sd).fillna(0.0).to_numpy(np.float32)   # holiday gaps -> 0 return
        self.X = np.stack([Z, np.abs(Z)], axis=-1)                             # (T, S, 2)
        self.ym, self.ys = self.Y[trm].mean(), self.Y[trm].std()
        self.YZ = ((self.Y - self.ym) / self.ys).to_numpy(np.float32)          # NaN where no target

    def windows(self, dates, lookback):
        want = set(pd.to_datetime(list(dates)))
        idx = [i for i, dt in enumerate(self.dates) if dt in want and i >= lookback - 1]
        X = np.stack([self.X[i - lookback + 1:i + 1] for i in idx])
        return X, self.YZ[idx], idx

    def to_original(self, P):
        return P * self.ys.to_numpy() + self.ym.to_numpy()


def masked_mse(p, y):
    m = ~torch.isnan(y)
    return ((p[m] - y[m]) ** 2).mean()


def train_ms(model, Xtr, Ytr, Xva, Yva, lr=5e-4, weight_decay=1e-3, batch=32, max_epochs=200,
             patience=15, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xtr_t, Ytr_t, Xva_t, Yva_t = map(torch.from_numpy, (Xtr, Ytr, Xva, Yva))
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
            loss = masked_mse(model(Xtr_t[b]), Ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = masked_mse(model(Xva_t), Yva_t).item()
        hist.append({"epoch": ep + 1, "train_loss": tl / len(perm), "val_loss": vl})
        if vl < best - 1e-4:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), time.time() - t0


def predict_ms(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()
