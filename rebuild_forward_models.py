import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.real_pipeline import add_ie_radius_and_tolerance_factor


DROP_COLS = [
    "Morphology",
    "Pyramid Direction",
    "Bottom Morphology",
    "Bottom Pyramid Directions",
]
CAP_CLEAN = {
    "Bottom pyramid height": 100.0,
    "Top pyramid height": 100.0,
    "Bottom silicon 1 Thickness": 200.0,
    "Bottom silicon 2 thickness": 100.0,
}
TARGETS = ["Voc", "FF", "PVK Jsc", "silicon Jsc"]
HGB_PARAMS = {
    "Voc": {
        "learning_rate": 0.04,
        "max_iter": 700,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 10,
        "l2_regularization": 0.1,
    },
    "FF": {
        "learning_rate": 0.03,
        "max_iter": 900,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
    },
    "PVK Jsc": {
        "learning_rate": 0.03,
        "max_iter": 900,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 10,
        "l2_regularization": 0.01,
    },
    "silicon Jsc": {
        "learning_rate": 0.03,
        "max_iter": 900,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
    },
}


def load_training_data(database_path, template):
    df = pd.read_excel(database_path)
    rename_map = {"I": "I  ", "Cl": "Cl "}
    for col in df.columns:
        if isinstance(col, str):
            normalized = " ".join(col.split())
            if normalized in CAP_CLEAN and normalized != col:
                rename_map[col] = normalized
    df = df.rename(columns=rename_map)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    required = list(
        dict.fromkeys(template["x_cols_fwd"] + TARGETS + list(CAP_CLEAN))
    )
    for col in required:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    for col, threshold in CAP_CLEAN.items():
        df.loc[df[col] > threshold, col] = np.nan

    composition_cols = ["Cs", "FA", "MA", "I  ", "Br", "Cl "]
    df = df.dropna(
        subset=[
            c
            for c in composition_cols + TARGETS + list(CAP_CLEAN)
            if c in df.columns
        ]
    ).reset_index(drop=True)
    return add_ie_radius_and_tolerance_factor(
        df,
        template["props"],
        rB=1.19,
    )


def make_estimator(model_name, seed, target=None):
    if model_name == "RF":
        return RandomForestRegressor(
            n_estimators=600,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "XGB":
        return XGBRegressor(
            n_estimators=800,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
        )
    return HistGradientBoostingRegressor(
        **HGB_PARAMS[target],
        random_state=seed,
    )


def train_ensemble(df, template, model_name, n_splits=5, seed=0, knn_k=10):
    x_cols = template["x_cols_fwd"]
    scaler = template["x_scaler_fwd"]
    Xn = scaler.transform(df[x_cols].to_numpy(np.float32)).astype(np.float32)
    targets = {
        target: df[target].to_numpy(np.float64)
        for target in TARGETS
    }

    finite = np.isfinite(Xn).all(axis=1)
    for values in targets.values():
        finite &= np.isfinite(values)
    Xn = Xn[finite]
    targets = {name: values[finite] for name, values in targets.items()}

    folds = []
    reports = []
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_index, (train_idx, val_idx) in enumerate(kfold.split(Xn), start=1):
        X_train = Xn[train_idx]
        X_val = Xn[val_idx]
        fold = {"fold": fold_index, "idx_tr": train_idx, "idx_va": val_idx}
        report = {
            "fold": fold_index,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
        }

        for target, values in targets.items():
            model = make_estimator(
                model_name,
                seed + fold_index,
                target=target,
            )
            model.fit(X_train, values[train_idx])
            prediction = model.predict(X_val)
            fold[target] = model
            key = target.replace(" ", "_")
            report[f"{key}_val_r2"] = float(r2_score(values[val_idx], prediction))
            report[f"{key}_val_mae"] = float(
                mean_absolute_error(values[val_idx], prediction)
            )

        knn = NearestNeighbors(n_neighbors=knn_k)
        knn.fit(X_train)
        train_distances, _ = knn.kneighbors(X_train)
        train_score = train_distances.mean(axis=1)
        threshold = float(np.percentile(train_score, 98.0))
        fold.update(
            {
                "knn": knn,
                "knn_train_score": train_score,
                "knn_thr": threshold,
            }
        )
        report["knn_thr"] = threshold
        folds.append(fold)
        reports.append(report)

    report_df = pd.DataFrame(reports)
    summary = {
        "n_samples": int(len(Xn)),
        "n_splits": n_splits,
        "knn_k": knn_k,
        "rB": 1.19,
        "estimator": type(folds[0]["Voc"]).__name__,
    }
    if model_name == "HGB":
        summary["target_params"] = HGB_PARAMS
    for column in report_df:
        if column.endswith("_val_r2") or column.endswith("_val_mae"):
            summary[f"{column}_mean"] = float(report_df[column].mean())
    summary["knn_thr_mean"] = float(report_df["knn_thr"].mean())

    return {
        "fold_models": folds,
        "report_df": report_df,
        "summary": summary,
        "n_splits": n_splits,
        "knn_k": knn_k,
        "rB": 1.19,
    }


def rebuild_models(database_path, models_path, model_names):
    database_path = Path(database_path)
    models_path = Path(models_path)
    template = joblib.load(models_path / "hgb_forward.pkl")
    df = load_training_data(database_path, template)

    x_cols = template["x_cols_fwd"]
    scaler = StandardScaler().fit(
        df[x_cols].to_numpy(np.float32)
    )
    training_template = {
        **template,
        "x_scaler_fwd": scaler,
    }

    summaries = {}
    for model_name in model_names:
        print(f"Training {model_name} on {len(df)} rows...")
        ensemble = train_ensemble(df, training_template, model_name)
        pack = {
            **training_template,
            "model_name": model_name,
            "ensemble": ensemble,
        }
        output = models_path / f"{model_name.lower()}_forward.pkl"
        temporary_output = output.with_suffix(".pkl.tmp")
        joblib.dump(pack, temporary_output, compress=3)
        temporary_output.replace(output)
        print(f"Saved {output}: {ensemble['summary']}")
        summaries[model_name] = ensemble["summary"]

    return {
        "rows": int(len(df)),
        "summaries": summaries,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "Database.xlsx",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=Path(__file__).resolve().parent / "models",
    )
    parser.add_argument(
        "--model",
        choices=["RF", "HGB", "XGB", "ALL"],
        default="ALL",
    )
    args = parser.parse_args()

    selected = ["RF", "HGB", "XGB"] if args.model == "ALL" else [args.model]
    rebuild_models(args.database, args.models, selected)


if __name__ == "__main__":
    main()
