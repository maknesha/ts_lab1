import pandas as pd
import numpy as np
from pathlib import Path


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def describe_series(s: pd.Series, name: str):
    s = s.dropna()
    return pd.Series({
        "count": s.count(),
        "mean": s.mean(),
        "var": s.var(ddof=1),
        "std": s.std(ddof=1),
        "min": s.min(),
        "q25": s.quantile(0.25),
        "median": s.median(),
        "q75": s.quantile(0.75),
        "max": s.max(),
        "skew": s.skew(),
        "kurtosis": s.kurtosis()
    }, name=name)


def fit_poly_trend(y: pd.Series, degree: int):
    x = np.arange(len(y))
    coeffs = np.polyfit(x, y.values, degree)
    poly = np.poly1d(coeffs)
    trend = pd.Series(poly(x), index=y.index)
    ss_res = ((y - trend) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else float("nan")
    residuals = y - trend
    return trend, residuals, r2
