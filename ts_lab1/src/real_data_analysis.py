import pandas as pd
import matplotlib.pyplot as plt

from .config import REAL_DATA_FILE, PLOTS_DIR, TABLES_DIR
from .utils import ensure_dir, describe_series, fit_poly_trend


def load_real_data():
    df = pd.read_excel(REAL_DATA_FILE)
    date_col = None
    for c in df.columns:
        if str(c).lower().startswith("дата") or "date" in str(c).lower():
            date_col = c
            break
    if date_col is None:
        raise ValueError("Не знайдено колонку з датою")
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True)
    df = df.set_index(date_col).sort_index()
    return df


def run_real_data_part():
    ensure_dir(PLOTS_DIR)
    ensure_dir(TABLES_DIR)

    df = load_real_data()
    cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cols = cols[:3]

    stats_levels = []
    stats_returns = []

    plt.figure(figsize=(10, 4))
    for c in cols:
        s = df[c].dropna()
        r = s.pct_change().dropna()
        stats_levels.append(describe_series(s, f"{c}_level"))
        stats_returns.append(describe_series(r, f"{c}_returns"))
        plt.plot(s.index, s)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "real_series.png")
    plt.close()

    pd.concat(stats_levels, axis=1).to_csv(TABLES_DIR / "real_levels_stats.csv")
    pd.concat(stats_returns, axis=1).to_csv(TABLES_DIR / "real_returns_stats.csv")

    main_col = cols[0]
    y = df[main_col].dropna()

    tr_lin, res_lin, r2_lin = fit_poly_trend(y, 1)
    tr_quad, res_quad, r2_quad = fit_poly_trend(y, 2)

    plt.figure(figsize=(10, 4))
    plt.plot(y.index, y)
    plt.plot(tr_lin.index, tr_lin)
    plt.plot(tr_quad.index, tr_quad)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "real_trends.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.hist(res_lin, bins=25, alpha=0.7)
    plt.hist(res_quad, bins=25, alpha=0.7)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "real_residuals.png")
    plt.close()

    pd.concat([
        describe_series(res_lin, "res_lin"),
        describe_series(res_quad, "res_quad")
    ], axis=1).to_csv(TABLES_DIR / "real_residuals_stats.csv")
