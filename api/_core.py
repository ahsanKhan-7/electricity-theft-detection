"""Scoring core: same cleaning and feature code as the notebook, numpy only."""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(os.path.dirname(HERE), "model")
EPS = 1e-9

_cache = {}


def load():
    if not _cache:
        import xgboost as xgb
        with open(os.path.join(MODEL_DIR, "meta.json")) as f:
            meta = json.load(f)
        booster = xgb.Booster()
        booster.load_model(os.path.join(MODEL_DIR, "xgb_model.json"))
        _cache["meta"] = meta
        _cache["booster"] = booster
    return _cache["meta"], _cache["booster"]


def interpolate_rows(X):
    X = X.copy()
    idx = np.arange(X.shape[1])
    miss = np.isnan(X)
    for i in np.where(miss.any(axis=1))[0]:
        ok = ~miss[i]
        X[i] = np.interp(idx, idx[ok], X[i][ok])
    return X


def cap_outliers(X, k=3.0):
    cap = X.mean(axis=1, keepdims=True) + k * X.std(axis=1, keepdims=True)
    return np.minimum(X, cap), int((X > cap).sum())


def acf(X, lag):
    Xc = X - X.mean(axis=1, keepdims=True)
    return (Xc[:, lag:] * Xc[:, :-lag]).sum(axis=1) / ((Xc ** 2).sum(axis=1) + EPS)


def calendar(start_date, T):
    d = np.datetime64(start_date, "D") + np.arange(T)
    days = d.astype("int64")
    dow = (days + 3) % 7  # 1970-01-01 was a Thursday, Monday = 0
    months_abs = d.astype("datetime64[M]").astype("int64")
    month = months_abs % 12 + 1
    year = months_abs // 12 + 1970
    return dow, month, year


def build_features(X_raw, X, start_date):
    n, T = X.shape
    dow, month, year = calendar(start_date, T)
    f = {}
    mean, std = X.mean(axis=1), X.std(axis=1)
    Xc = X - mean[:, None]
    m2, m3 = (Xc ** 2).mean(axis=1), (Xc ** 3).mean(axis=1)
    f["mean"] = mean
    f["std"] = std
    f["skew"] = m3 / (m2 ** 1.5 + EPS)
    f["zero_ratio"] = (X_raw == 0).mean(axis=1)
    f["missing_ratio"] = np.isnan(X_raw).mean(axis=1)
    f["low_day_ratio"] = (X < 0.2 * mean[:, None]).mean(axis=1)
    f["acf_lag1"] = acf(X, 1)
    f["acf_lag7"] = acf(X, 7)
    weekend = dow >= 5
    f["weekend_weekday_ratio"] = X[:, weekend].mean(axis=1) / (X[:, ~weekend].mean(axis=1) + EPS)
    t = np.arange(T) - (T - 1) / 2
    f["trend_slope"] = ((Xc * t).sum(axis=1) / (t ** 2).sum()) * T / (mean + EPS)
    k = min(90, T // 4)
    f["last_vs_first"] = X[:, -k:].mean(axis=1) / (X[:, :k].mean(axis=1) + EPS)
    ym = (year - year.min()) * 12 + month - 1
    M = np.stack([X[:, ym == g].mean(axis=1) for g in np.unique(ym)], axis=1)
    f["monthly_cv"] = M.std(axis=1) / (M.mean(axis=1) + EPS)
    for c in ["weekend_weekday_ratio", "last_vs_first", "monthly_cv"]:
        f[c] = np.clip(f[c], 0, 50)
    for c in f:
        f[c] = np.nan_to_num(f[c], nan=0.0, posinf=0.0, neginf=0.0)
    return f


def score(rows, start_date):
    """rows: list of lists (None = missing). Returns list of result dicts."""
    import xgboost as xgb
    meta, booster = load()
    X_raw = np.array([[np.nan if v is None else float(v) for v in r] for r in rows], dtype=np.float64)
    X_raw[X_raw < 0] = np.nan
    n, T = X_raw.shape
    valid = (np.nan_to_num(X_raw, nan=0.0) > 0).any(axis=1)
    X = X_raw.copy()
    X[~valid] = 0.0
    X = interpolate_rows(X) if valid.any() else X
    X, _ = cap_outliers(X)
    feats = build_features(X_raw, X, start_date)
    names = meta["features"]
    M = np.stack([feats[c] for c in names], axis=1).astype(np.float32)
    d = xgb.DMatrix(M, feature_names=names)
    p = booster.predict(d)
    contrib = booster.predict(d, pred_contribs=True)
    q = np.array(meta["score_quantiles"])
    pct = np.searchsorted(q, p, side="right") - 1
    pct = np.clip(pct, 0, 100)
    out = []
    for i in range(n):
        if not valid[i]:
            out.append({"error": "No positive reading in this series, cannot score."})
            continue
        order = np.argsort(-contrib[i, :-1])
        reasons = []
        for j in order[:3]:
            if contrib[i, j] <= 0:
                break
            reasons.append({"feature": names[j], "label": meta["feature_labels"].get(names[j], names[j]),
                            "value": round(float(M[i, j]), 4), "push": round(float(contrib[i, j]), 3)})
        tp = meta["tier_percentiles"]
        tier = "High" if pct[i] >= tp["high"] else ("Medium" if pct[i] >= tp["medium"] else "Low")
        out.append({
            "score": round(float(p[i]), 4),
            "percentile": int(pct[i]),
            "tier": tier,
            "flag": bool(p[i] >= meta["threshold"]),
            "reasons": reasons,
            "series": [None if np.isnan(v) else round(float(v), 2) for v in X_raw[i]],
            "cleaned": [round(float(v), 2) for v in X[i]],
            "missing_ratio": round(float(feats["missing_ratio"][i]), 4),
        })
    return out
