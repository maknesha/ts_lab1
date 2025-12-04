import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import PLOTS_DIR, TABLES_DIR
from .utils import ensure_dir, describe_series


def normal_noise(n, sigma, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, sigma, n)


def exp_noise_centered(n, scale, seed=0):
    rng = np.random.default_rng(seed + 1)
    x = rng.exponential(scale, n)
    return x - x.mean()


def linear_trend(n, a, b):
    t = np.arange(n)
    return a * t + b


def quadratic_trend(n, a, b, c):
    t = np.arange(n)
    return a * t ** 2 + b * t + c


def run_synthetic_part():
    ensure_dir(PLOTS_DIR)
    ensure_dir(TABLES_DIR)

    n = 365
    sigma = 0.3
    scale = 0.3
    seed = 22

    norm = normal_noise(n, sigma, seed)
    exp = exp_noise_centered(n, scale, seed)

    noise_df = pd.DataFrame({"normal": norm, "exp": exp})
    noise_df.to_excel(TABLES_DIR / "synthetic_noise.xlsx", index=False)

    stats = pd.concat([
        describe_series(noise_df["normal"], "normal"),
        describe_series(noise_df["exp"], "exp")
    ], axis=1)
    stats.to_csv(TABLES_DIR / "synthetic_noise_stats.csv")

    plt.figure(figsize=(8, 4))
    plt.hist(norm, bins=25, alpha=0.7)
    plt.hist(exp, bins=25, alpha=0.7)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "noise_hist.png")
    plt.close()

    lt = linear_trend(n, 0.01, 38)
    qt = quadratic_trend(n, 1e-4, 0.01, 38)

    models = {
        "lin_norm": lt + norm,
        "lin_exp": lt + exp,
        "quad_norm": qt + norm,
        "quad_exp": qt + exp
    }

    models_df = pd.DataFrame(models)
    models_df.to_excel(TABLES_DIR / "synthetic_models.xlsx", index=False)

    model_stats = pd.concat(
        [describe_series(models_df[c], c) for c in models_df.columns],
        axis=1
    )
    model_stats.to_csv(TABLES_DIR / "synthetic_models_stats.csv")

    t = np.arange(n)
    plt.figure(figsize=(9, 4))
    plt.plot(t, lt)
    plt.plot(t, models["lin_norm"])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "example_model.png")
    plt.close()
