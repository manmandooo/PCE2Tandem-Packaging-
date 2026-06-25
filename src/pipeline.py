import numpy as np
import pandas as pd


def recommend_structures(target_pce, n_candidates=1000, top_k=10):
    candidates = generate_candidates(
        target_pce=target_pce,
        n_candidates=n_candidates
    )

    evaluated = predict_performance(candidates)

    ranked = rank_candidates(
        evaluated=evaluated,
        target_pce=target_pce
    )

    top = ranked.head(top_k).reset_index(drop=True)
    top.insert(0, "Rank", np.arange(1, len(top) + 1))

    return top


def generate_candidates(target_pce, n_candidates):
    rng = np.random.default_rng(0)

    df = pd.DataFrame({
        "Cs": rng.uniform(0.0, 1.0, n_candidates),
        "FA": rng.uniform(0.0, 1.0, n_candidates),
        "MA": rng.uniform(0.0, 0.2, n_candidates),
        "Br": rng.uniform(0.0, 1.0, n_candidates),
        "perovskite_bandgap": rng.uniform(1.55, 1.85, n_candidates),
        "perovskite_thickness": rng.uniform(300, 1200, n_candidates)
    })

    total_a = df[["Cs", "FA", "MA"]].sum(axis=1)

    df["Cs"] = df["Cs"] / total_a
    df["FA"] = df["FA"] / total_a
    df["MA"] = df["MA"] / total_a

    df["I"] = 1.0 - df["Br"]
    df["Cl"] = 0.0

    return df


def predict_performance(candidates):
    df = candidates.copy()

    df["PCE_pred"] = (
        28.0
        + 2.0 * df["Cs"]
        + 1.2 * df["FA"]
        - 0.8 * df["MA"]
        - 1.5 * np.abs(df["Br"] - 0.25)
    )

    df["total_Jsc_pred"] = (
        18.0
        + 1.5 * df["FA"]
        - 0.8 * df["Br"]
    )

    df["mismatch_pred"] = np.abs(
        20.0 - df["total_Jsc_pred"]
    )

    rng = np.random.default_rng(1)

    df["uncertainty"] = rng.uniform(
        0.05,
        0.5,
        len(df)
    )

    df["ood_score"] = rng.uniform(
        0.1,
        1.5,
        len(df)
    )

    return df


def rank_candidates(evaluated, target_pce):
    df = evaluated.copy()

    df["PCE_error"] = np.abs(
        df["PCE_pred"] - target_pce
    )

    df["score"] = (
        df["PCE_error"]
        + 0.3 * df["mismatch_pred"]
        + 0.5 * df["uncertainty"]
        + 0.2 * df["ood_score"]
    )

    df = df.sort_values(
        "score",
        ascending=True
    )

    display_cols = [
        "Cs",
        "FA",
        "MA",
        "I",
        "Br",
        "Cl",
        "perovskite_bandgap",
        "perovskite_thickness",
        "PCE_pred",
        "PCE_error",
        "total_Jsc_pred",
        "mismatch_pred",
        "uncertainty",
        "ood_score",
        "score"
    ]

    return df[display_cols]