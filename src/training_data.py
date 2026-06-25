from datetime import datetime
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from rebuild_forward_models import (
    CAP_CLEAN,
    DROP_COLS,
    TARGETS,
    rebuild_models,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "Database.xlsx"
BACKUP_DIR = DATA_DIR / "backups"
MODEL_DIR = BASE_DIR / "models"

ENGINEERED_COLUMNS = {
    "A_IE_avg",
    "X_IE_avg",
    "A_IE_var",
    "X_IE_var",
    "IE_diff_AminusX",
    "A_radius_avg",
    "X_radius_avg",
    "A_radius_var",
    "X_radius_var",
    "radius_diff_AminusX",
    "A_radius_over_X_radius",
    "tolerance_factor_t",
}


def normalize_columns(df):
    rename_map = {"I": "I  ", "Cl": "Cl "}
    for column in df.columns:
        if not isinstance(column, str):
            continue
        normalized = " ".join(column.split())
        if normalized in CAP_CLEAN and normalized != column:
            rename_map[column] = normalized
    return df.rename(columns=rename_map)


def read_uploaded_data(file_name, file_bytes):
    suffix = Path(file_name).suffix.lower()
    stream = BytesIO(file_bytes)
    if suffix == ".csv":
        try:
            df = pd.read_csv(stream, encoding="utf-8-sig")
        except UnicodeDecodeError:
            stream.seek(0)
            df = pd.read_csv(stream, encoding="cp949")
    elif suffix == ".xlsx":
        df = pd.read_excel(stream)
    else:
        raise ValueError("Excel(.xlsx) 또는 CSV 파일만 사용할 수 있습니다.")
    return normalize_columns(df)


def required_input_columns():
    template = joblib.load(MODEL_DIR / "hgb_forward.pkl")
    raw_features = [
        column
        for column in template["x_cols_fwd"]
        if column not in ENGINEERED_COLUMNS
    ]
    return list(dict.fromkeys(raw_features + TARGETS))


def validate_uploaded_data(df):
    required = required_input_columns()
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("필수 열이 없습니다: " + ", ".join(missing))

    checked = df.copy()
    for column in required:
        checked[column] = pd.to_numeric(checked[column], errors="coerce")
    checked = checked.replace([np.inf, -np.inf], np.nan)

    valid_mask = checked[required].notna().all(axis=1)
    valid = checked.loc[valid_mask].copy()
    invalid_count = int((~valid_mask).sum())
    if valid.empty:
        raise ValueError("숫자값이 완전한 유효 행이 없습니다.")

    return valid, {
        "uploaded_rows": int(len(df)),
        "valid_rows": int(len(valid)),
        "invalid_rows": invalid_count,
    }


def current_training_rows():
    if not DATABASE_PATH.exists():
        return 0
    return int(len(pd.read_excel(DATABASE_PATH)))


def append_and_retrain(file_name, file_bytes):
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(f"기본 학습 데이터가 없습니다: {DATABASE_PATH}")

    uploaded = read_uploaded_data(file_name, file_bytes)
    valid, stats = validate_uploaded_data(uploaded)
    existing = normalize_columns(pd.read_excel(DATABASE_PATH))

    valid = valid.drop(
        columns=[column for column in DROP_COLS if column in valid.columns],
        errors="ignore",
    )
    key_columns = required_input_columns()
    existing_keys = existing[key_columns].copy()
    for column in key_columns:
        existing_keys[column] = pd.to_numeric(
            existing_keys[column],
            errors="coerce",
        ).astype(np.float64)

    valid_unique = valid.drop_duplicates(
        subset=key_columns,
        keep="first",
    ).copy()
    valid_keys = valid_unique[key_columns].astype(np.float64)
    existing_hashes = set(
        pd.util.hash_pandas_object(
            existing_keys,
            index=False,
        ).to_numpy()
    )
    valid_hashes = pd.util.hash_pandas_object(
        valid_keys,
        index=False,
    )
    new_rows = valid_unique.loc[
        ~valid_hashes.isin(existing_hashes)
    ].copy()

    duplicate_rows = int(len(valid) - len(new_rows))
    if new_rows.empty:
        return {
            **stats,
            "added_rows": 0,
            "duplicate_rows": duplicate_rows,
            "total_rows": int(len(existing)),
            "backup_path": None,
            "training": None,
        }

    combined = pd.concat(
        [existing, new_rows],
        ignore_index=True,
        sort=False,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"Database_{timestamp}.xlsx"
    existing.to_excel(backup_path, index=False)

    temporary_database = DATA_DIR / "Database.new.xlsx"
    combined.to_excel(temporary_database, index=False)

    try:
        result = rebuild_models(
            temporary_database,
            MODEL_DIR,
            ["HGB"],
        )
        temporary_database.replace(DATABASE_PATH)
    except Exception:
        temporary_database.unlink(missing_ok=True)
        raise

    return {
        **stats,
        "added_rows": int(len(new_rows)),
        "duplicate_rows": duplicate_rows,
        "total_rows": int(len(combined)),
        "backup_path": str(backup_path),
        "training": result,
    }
