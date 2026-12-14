"""Geo-level Marketing Mix Model (MMM): adstock + Hill saturation, ROI, and budget optimization.

Model (per geo g, week t, all quantities per capita)
----------------------------------------------------
revenue_gt = alpha_g + trend_t + seasonality_t + gamma' controls_gt
             + sum_c beta_c * Hill(Adstock(spend_gct; theta_c); K_c, s_c) + error_gt

* Adstock (carry-over):       a_t = x_t + theta * a_{t-1}, computed within each geo
* Hill (diminishing returns): h(a) = a^s / (a^s + K^s)
* Geo fixed effects alpha_g absorb market size and baseline demand differences.
* Media coefficients beta_c >= 0 (bounded least squares).
* Non-linear hyperparameters (theta, K, s) are tuned with differential evolution on a time-based
  holdout (last weeks of every geo), so the model is chosen for forecasting, not in-sample fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, lsq_linear, minimize

CHANNELS = ["Channel0", "Channel1", "Channel2", "Channel3"]
CONTROLS = ["competitor_activity_score_control", "sentiment_score_control"]


# ----------------------------------------------------------------------------- data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"]).sort_values(["geo", "time"]).reset_index(drop=True)
    df["revenue"] = df["conversions"] * df["revenue_per_conversion"]
    df["revenue_pc"] = df["revenue"] / df["population"]
    for c in CHANNELS:
        df[f"{c}_spend_pc"] = df[f"{c}_spend"] / df["population"]
    df["t"] = df.groupby("geo").cumcount()
    return df


def spend_pc(df: pd.DataFrame) -> np.ndarray:
    return df[[f"{c}_spend_pc" for c in CHANNELS]].to_numpy(float)


# ----------------------------------------------------------------------------- transforms
def adstock_panel(x: np.ndarray, theta: float, t: np.ndarray) -> np.ndarray:
    """Geometric adstock that restarts at t == 0 (start of each geo's series)."""
    out = np.empty_like(x, dtype=float)
    carry = 0.0
    for i in range(len(x)):
        carry = x[i] + (theta * carry if t[i] > 0 else 0.0)
        out[i] = carry
    return out


def hill(x: np.ndarray, k: float, s: float) -> np.ndarray:
    x = np.maximum(x, 0.0)
    return x**s / (x**s + k**s)


def base_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    geos = sorted(df["geo"].unique())
    cols, names = [], []
    for g in geos:  # geo fixed effects (no global intercept)
        cols.append((df["geo"] == g).to_numpy(float))
        names.append(f"geo_{g}")
    n_t = df["t"].max() + 1
    cols.append(df["t"].to_numpy(float) / n_t)
    names.append("trend")
    week = df["time"].dt.isocalendar().week.to_numpy().astype(float)
    for h in (1, 2):
        cols += [np.sin(2 * np.pi * h * week / 52.18), np.cos(2 * np.pi * h * week / 52.18)]
        names += [f"sin{h}", f"cos{h}"]
    for c in CONTROLS:
        cols.append(df[c].to_numpy(float))
        names.append(c)
    return np.column_stack(cols), names


# ----------------------------------------------------------------------------- model
@dataclass
class MMM:
    theta: np.ndarray
    k: np.ndarray
    s: np.ndarray
    coef: np.ndarray | None = None
    y_scale: float = 1.0
    base_names: list[str] = field(default_factory=list)

    def media_features(self, df: pd.DataFrame, sp: np.ndarray) -> np.ndarray:
        t = df["t"].to_numpy()
        return np.column_stack(
            [hill(adstock_panel(sp[:, i], self.theta[i], t), self.k[i], self.s[i]) for i in range(sp.shape[1])]
        )

    def design(self, df, sp=None, base=None):
        if base is None:
            base, self.base_names = base_features(df)
        return np.column_stack([base, self.media_features(df, spend_pc(df) if sp is None else sp)])

    def fit(self, df, rows=None, base=None) -> "MMM":
        X = self.design(df, base=base)
        y = df["revenue_pc"].to_numpy(float)
        if rows is not None:
            X, y = X[rows], y[rows]
        self.y_scale = y.mean()
        nb = X.shape[1] - len(CHANNELS)
        lb = np.r_[np.full(nb, -np.inf), np.zeros(len(CHANNELS))]
        self.coef = lsq_linear(X, y / self.y_scale, bounds=(lb, np.full(X.shape[1], np.inf))).x
        return self

    def predict_pc(self, df, sp=None, base=None):
        return self.design(df, sp, base) @ self.coef * self.y_scale

    def contributions(self, df, sp=None) -> pd.DataFrame:
        """Media-driven revenue in dollars, per row and channel."""
        sp = spend_pc(df) if sp is None else sp
        m = self.media_features(df, sp) * self.coef[-len(CHANNELS):] * self.y_scale
        return pd.DataFrame(m * df["population"].to_numpy()[:, None], columns=CHANNELS, index=df.index)


# ----------------------------------------------------------------------------- tuning
def tune(df: pd.DataFrame, holdout_weeks: int = 26, seed: int = 7, maxiter: int = 25):
    n_t = df["t"].max() + 1
    train = (df["t"] < n_t - holdout_weeks).to_numpy()
    test = ~train
    y = df["revenue_pc"].to_numpy(float)
    base, _ = base_features(df)
    sp = spend_pc(df)
    ref = np.median(sp[sp > 0].reshape(-1)) if False else np.array([np.median(sp[sp[:, i] > 0, i]) for i in range(sp.shape[1])])
    n = len(CHANNELS)
    bounds = [(0.0, 0.7)] * n + [(0.2, 3.0)] * n + [(0.6, 3.0)] * n

    def unpack(p):
        theta = p[:n]
        k = p[n : 2 * n] * ref / (1 - theta)  # K relative to typical steady-state adstock
        return theta, k, p[2 * n :]

    def loss(p):
        m = MMM(*unpack(p)).fit(df, train, base=base)
        pred = m.predict_pc(df, base=base)
        return np.mean(((y[test] - pred[test]) / y[test]) ** 2)

    res = differential_evolution(loss, bounds, seed=seed, maxiter=maxiter, popsize=10, tol=1e-8, polish=False, workers=1)
    return MMM(*unpack(res.x)), train, test


# ----------------------------------------------------------------------------- metrics
def mape(y, p):
    return float(np.mean(np.abs((y - p) / y)))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def roi_table(model: MMM, df: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    sp = spend_pc(df)
    base = model.contributions(df, sp).to_numpy()[rows]
    spend_usd = df[[f"{c}_spend" for c in CHANNELS]].to_numpy(float)[rows]
    out = []
    for i, c in enumerate(CHANNELS):
        bumped = sp.copy()
        bumped[:, i] *= 1.01
        extra = model.contributions(df, bumped).to_numpy()[rows, i].sum() - base[:, i].sum()
        out.append(
            {
                "channel": c,
                "spend": spend_usd[:, i].sum(),
                "incremental_revenue": base[:, i].sum(),
                "roi": base[:, i].sum() / spend_usd[:, i].sum(),
                "marginal_roi": extra / (0.01 * spend_usd[:, i].sum()),
            }
        )
    return pd.DataFrame(out).set_index("channel")


def bootstrap_roi(model: MMM, df: pd.DataFrame, rows: np.ndarray, n_boot: int = 200, block: int = 8, seed: int = 0):
    """Moving-block bootstrap over weeks (same weeks for all geos keeps cross-geo correlation);
    hyperparameters fixed, linear coefficients refit."""
    rng = np.random.default_rng(seed)
    base, _ = base_features(df)
    fitted = model.predict_pc(df, base=base)
    resid = df["revenue_pc"].to_numpy() - fitted
    n_t = df["t"].max() + 1
    t = df["t"].to_numpy()
    geo_start = df.groupby("geo").cumcount().eq(0).to_numpy().nonzero()[0]
    out = []
    for _ in range(n_boot):
        starts = rng.integers(0, n_t - block, size=int(np.ceil(n_t / block)))
        tmap = np.concatenate([np.arange(s, s + block) for s in starts])[:n_t]
        idx = (geo_start[:, None] + tmap[None, :]).reshape(-1)  # rows are sorted geo, t
        df_b = df.copy()
        df_b["revenue_pc"] = fitted + resid[idx]
        m = MMM(model.theta, model.k, model.s).fit(df_b, base=base)
        out.append(roi_table(m, df_b, rows)["roi"].to_numpy())
    return pd.DataFrame(out, columns=CHANNELS)


# ----------------------------------------------------------------------------- budget optimization
def optimize_budget(model: MMM, df: pd.DataFrame, rows: np.ndarray, max_shift: float = 0.3):
    """Same total budget, each channel scaled by a multiplier within +/- max_shift."""
    sp = spend_pc(df)
    spend_usd = df[[f"{c}_spend" for c in CHANNELS]].to_numpy(float)[rows].sum(axis=0)

    def media_rev(mult):
        s2 = sp.copy()
        s2[rows] *= mult
        return model.contributions(df, s2).to_numpy()[rows].sum()

    cons = {"type": "eq", "fun": lambda m: (m * spend_usd).sum() / spend_usd.sum() - 1.0}
    res = minimize(
        lambda m: -media_rev(m) / 1e6,
        np.ones(len(CHANNELS)),
        bounds=[(1 - max_shift, 1 + max_shift)] * len(CHANNELS),
        constraints=[cons],
        method="SLSQP",
    )
    plan = pd.DataFrame(
        {"current_spend": spend_usd, "optimized_spend": spend_usd * res.x, "change_pct": (res.x - 1) * 100},
        index=CHANNELS,
    )
    return plan, media_rev(np.ones(len(CHANNELS))), media_rev(res.x)


def response_curve(model: MMM, df: pd.DataFrame, rows: np.ndarray, channel: str, mults=np.linspace(0, 2, 41)):
    i = CHANNELS.index(channel)
    sp = spend_pc(df)
    spend = df[f"{channel}_spend"].to_numpy(float)[rows].sum()
    rev = []
    for m in mults:
        s2 = sp.copy()
        s2[rows, i] *= m
        rev.append(model.contributions(df, s2).to_numpy()[rows, i].sum())
    return pd.DataFrame({"spend": spend * mults, "incremental_revenue": rev, "multiplier": mults})
