from pathlib import Path
import joblib

MODEL_DIR = Path(__file__).resolve().parent / "models"

files = [
    "rf_forward.pkl",
    "hgb_forward.pkl",
    "xgb_forward.pkl"
]

for fname in files:
    path = MODEL_DIR / fname
    pack = joblib.load(path)

    print("\n====", fname, "====")
    print("model_name:", pack.get("model_name"))

    print("x_cols_fwd length:", len(pack["x_cols_fwd"]))
    print("first 10 x_cols_fwd:", pack["x_cols_fwd"][:10])

    fm0 = pack["ensemble"]["fold_models"][0]

    for target in ["Voc", "FF", "PVK Jsc", "silicon Jsc"]:
        print(target, type(fm0[target]))

    print("knn_thr:", fm0.get("knn_thr"))
