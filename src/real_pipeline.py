import os
import numpy as np
import pandas as pd
import joblib
import torch

from src.model_defs import CondVAE_XgivenY, CondVAE_YgivenP


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

DEVICE = torch.device("cpu")


CAP10_COLS = [
    "Top pyramid height",
    "Bottom pyramid height",
    "Bottom silicon 1 Thickness",
]

CAP100_COLS = [
    "Bottom silicon 2 thickness"
]

def _from_u_0_10(u, cap=10.0):
    s = 1.0 / (1.0 + np.exp(-u))
    return cap * s


def _from_u_0_100(u, cap=100.0):
    s = 1.0 / (1.0 + np.exp(-u))
    return cap * s


def decode_u_to_physical(x_df):
    x = x_df.copy()

    for c in CAP10_COLS:
        ucol = c + "_u10"
        if ucol in x.columns:
            u = x[ucol].astype(np.float64).to_numpy()
            x[c] = _from_u_0_10(u, cap=10.0)
            x = x.drop(columns=[ucol])

    for c in CAP100_COLS:
        ucol = c + "_u100"
        if ucol in x.columns:
            u = x[ucol].astype(np.float64).to_numpy()
            x[c] = _from_u_0_100(u, cap=100.0)
            x = x.drop(columns=[ucol])

    return x

def normalize_generated_column_names(df):
    d = df.copy()

    rename_map = {
        "I": "I  ",
        "Cl": "Cl ",
        "Bottom silicon 1 thickness": "Bottom silicon 1 Thickness",
        "Bottom silicon 2 Thickness": "Bottom silicon 2 thickness",
        "Perovskite Thickness": "perovskite Thickness",
        "perovskite thickness": "perovskite Thickness",
        "Perovskite band gap": "perovskite band gap",
        "perovskite_bandgap": "perovskite band gap",
        "perovskite_thickness": "perovskite Thickness",
    }

    for old, new in rename_map.items():
        if old in d.columns and new not in d.columns:
            d = d.rename(columns={old: new})

    return d

def restore_from_log_cols(x_df, log_spec):
    x = x_df.copy()

    for c_log, spec in log_spec.items():
        if c_log not in x.columns:
            continue

        if len(spec) == 2:
            c_raw, mode = spec
            base = 10.0
        elif len(spec) == 3:
            c_raw, base, mode = spec
            base = float(base)
        else:
            raise ValueError(f"log_spec[{c_log}] length must be 2 or 3")

        v = x[c_log].astype(np.float64).to_numpy()

        if mode == "pow10":
            x[c_raw] = base ** v
        elif mode == "exp":
            x[c_raw] = np.exp(v)
        else:
            raise ValueError(f"unknown mode: {mode}")

    drop_logs = [c for c in log_spec.keys() if c in x.columns]

    if drop_logs:
        x = x.drop(columns=drop_logs)

    return x


def enforce_physical_constraints(x_df):
    x = x_df.copy()

    for c in ["PVK m1", "Silicon m1"]:
        if c in x.columns:
            x[c] = x[c].clip(lower=0.05)

    for c in ["PVK Rsh", "Silicon Rsh"]:
        if c in x.columns:
            x[c] = x[c].clip(lower=1.0)

    for c in ["PVK Rs", "Silicon Rs"]:
        if c in x.columns:
            x[c] = x[c].clip(lower=1e-6)

    for c in ["PVK J01", "Silicon J01"]:
        if c in x.columns:
            x[c] = x[c].clip(lower=1e-20)

    for c in [
        "Top pyramid height",
        "Top pyramid angle",
        "silicon thickness",
        "ETL Thickness",
        "perovskite Thickness",
        "HTL thickness",
        "Bottom pyramid height",
        "Bottom pyramid angle",
        "Bottom silicon 1 Thickness",
        "Bottom silicon 2 thickness"
    ]:
        if c in x.columns:
            x[c] = x[c].clip(lower=0.0)

    if "perovskite band gap" in x.columns:
        x["perovskite band gap"] = x["perovskite band gap"].clip(0.8, 2.5)

    return x


def clip_and_renorm_composition(df_in):
    d = df_in.copy()

    a_cols = ["Cs", "FA", "MA"]
    x_cols = ["I  ", "Br", "Cl "]

    for c in a_cols + x_cols:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
            d[c] = d[c].clip(lower=0.0)

    if all(c in d.columns for c in a_cols):
        a_sum = d[a_cols].sum(axis=1).replace(0.0, 1.0)
        d[a_cols] = d[a_cols].div(a_sum, axis=0)

    if all(c in d.columns for c in x_cols):
        x_sum = d[x_cols].sum(axis=1).replace(0.0, 1.0)
        d[x_cols] = d[x_cols].div(x_sum, axis=0)

    return d


def add_ie_radius_and_tolerance_factor(
    df,
    props,
    a_cols=("Cs", "FA", "MA"),
    x_cols=("I  ", "Br", "Cl "),
    rB=1.19
):
    d = df.copy()

    for c in list(a_cols) + list(x_cols):
        if c not in d.columns:
            raise KeyError(f"missing composition column: {c}")
        d[c] = pd.to_numeric(d[c], errors="coerce")

    a_sum = d[list(a_cols)].sum(axis=1).replace(0, np.nan)
    x_sum = d[list(x_cols)].sum(axis=1).replace(0, np.nan)

    A = d[list(a_cols)].div(a_sum, axis=0)
    X = d[list(x_cols)].div(x_sum, axis=0)

    def wavg(W, key):
        out = np.zeros(len(W), dtype=np.float64)
        for sp in W.columns:
            if sp not in props or key not in props[sp] or props[sp][key] is None:
                raise ValueError(f"props[{sp}][{key}] missing")
            out += W[sp].to_numpy(np.float64) * float(props[sp][key])
        return out

    def wvar(W, key, avg):
        out = np.zeros(len(W), dtype=np.float64)
        for sp in W.columns:
            val = float(props[sp][key])
            out += W[sp].to_numpy(np.float64) * (val - avg) ** 2
        return out

    d["A_IE_avg"] = wavg(A, "IE")
    d["X_IE_avg"] = wavg(X, "IE")
    d["A_IE_var"] = wvar(A, "IE", d["A_IE_avg"].to_numpy(np.float64))
    d["X_IE_var"] = wvar(X, "IE", d["X_IE_avg"].to_numpy(np.float64))
    d["IE_diff_AminusX"] = d["A_IE_avg"] - d["X_IE_avg"]

    d["A_radius_avg"] = wavg(A, "radius")
    d["X_radius_avg"] = wavg(X, "radius")
    d["A_radius_var"] = wvar(A, "radius", d["A_radius_avg"].to_numpy(np.float64))
    d["X_radius_var"] = wvar(X, "radius", d["X_radius_avg"].to_numpy(np.float64))
    d["radius_diff_AminusX"] = d["A_radius_avg"] - d["X_radius_avg"]
    d["A_radius_over_X_radius"] = d["A_radius_avg"] / d["X_radius_avg"]

    rA = d["A_radius_avg"].to_numpy(np.float64)
    rX = d["X_radius_avg"].to_numpy(np.float64)
    denom = np.sqrt(2.0) * (float(rB) + rX)
    d["tolerance_factor_t"] = (rA + rX) / denom

    return d


def load_generator():
    meta = joblib.load(os.path.join(MODEL_DIR, "generator_meta.pkl"))
    ckpt = torch.load(
        os.path.join(MODEL_DIR, "generator_models.pt"),
        map_location=DEVICE,
        weights_only=False,
    )

    y_scaler = meta["y_scaler"]
    p_scaler = meta["p_scaler"]

    model_x = CondVAE_XgivenY(
        x_dim=int(ckpt["x_dim"]),
        y_dim=int(ckpt["y_dim"]),
        z_dim=int(ckpt["model_x_z_dim"]),
        h=int(ckpt.get("hidden_dim", 128))
    )

    p2y = CondVAE_YgivenP(
        p_dim=int(ckpt.get("p_dim", 1)),
        y_dim=int(ckpt["y_dim"]),
        z_dim=int(ckpt["p2y_z_dim"]),
        h=int(ckpt.get("hidden_dim", 128)),
        voc_min=ckpt["voc_min"],
        voc_max=ckpt["voc_max"],
        ff_min=ckpt["ff_min"],
        ff_max=ckpt["ff_max"],
        pvk_min=ckpt["pvk_min"],
        pvk_max=ckpt["pvk_max"],
        si_min=ckpt["si_min"],
        si_max=ckpt["si_max"],
        y_mean=y_scaler.mean_,
        y_scale=y_scaler.scale_,
    )

    model_x.load_state_dict(ckpt["model_x_state_dict"])
    p2y.load_state_dict(ckpt["p2y_state_dict"], strict=False)
    
    model_x.to(DEVICE).eval()
    p2y.to(DEVICE).eval()

    return model_x, p2y, meta


def load_j2y_generator():
    meta = joblib.load(os.path.join(MODEL_DIR, "j2y_generator_meta.pkl"))
    ckpt = torch.load(
        os.path.join(MODEL_DIR, "j2y_generator_models.pt"),
        map_location=DEVICE,
        weights_only=False,
    )
    y_scaler = meta["y_scaler"]

    model_x = CondVAE_XgivenY(
        x_dim=int(ckpt["x_dim"]),
        y_dim=int(ckpt["y_dim"]),
        z_dim=int(ckpt["model_x_z_dim"]),
        h=int(ckpt.get("hidden_dim", 128)),
    )
    j2y = CondVAE_YgivenP(
        p_dim=int(ckpt.get("p_dim", 1)),
        y_dim=int(ckpt["y_dim"]),
        z_dim=int(ckpt["p2y_z_dim"]),
        h=int(ckpt.get("hidden_dim", 128)),
        voc_min=ckpt["voc_min"],
        voc_max=ckpt["voc_max"],
        ff_min=ckpt["ff_min"],
        ff_max=ckpt["ff_max"],
        pvk_min=ckpt["pvk_min"],
        pvk_max=ckpt["pvk_max"],
        si_min=ckpt["si_min"],
        si_max=ckpt["si_max"],
        y_mean=y_scaler.mean_,
        y_scale=y_scaler.scale_,
    )
    model_x.load_state_dict(ckpt["model_x_state_dict"])
    j2y.load_state_dict(ckpt["p2y_state_dict"], strict=False)
    model_x.to(DEVICE).eval()
    j2y.to(DEVICE).eval()
    return model_x, j2y, meta


def sample_ybase_from_pce(pce_target, n, z_clip, p2y, meta):
    y_scaler = meta["y_scaler"]
    p_scaler = meta["p_scaler"]
    y_base_cols = meta["y_base_cols"]
    ff_is_percent = meta["ff_is_percent"]

    p_in = np.array([[float(pce_target)]], dtype=np.float32)
    p_n = p_scaler.transform(p_in).astype(np.float32)
    p_t = torch.from_numpy(p_n).to(DEVICE).repeat(n, 1)

    z = torch.randn(n, p2y.mu.out_features, device=DEVICE)
    z = torch.clamp(z, -z_clip, z_clip)

    with torch.no_grad():
        yb_n = p2y.decode(z, p_t)
        yb_raw = y_scaler.inverse_transform(
            yb_n.cpu().numpy()
        ).astype(np.float32)

    yb_df = pd.DataFrame(yb_raw, columns=y_base_cols)

    pvk = yb_df["PVK Jsc"].to_numpy()
    si = yb_df["silicon Jsc"].to_numpy()
    ff = yb_df["FF"].to_numpy()
    voc = yb_df["Voc"].to_numpy()

    yb_df["mismatch"] = np.abs(si - pvk)
    yb_df["total Jsc"] = np.minimum(si, pvk)

    if ff_is_percent:
        yb_df["PCE_phys"] = voc * yb_df["total Jsc"] * (ff / 100.0)
    else:
        yb_df["PCE_phys"] = voc * yb_df["total Jsc"] * ff

    yb_df["PCE_target"] = float(pce_target)

    return yb_df


def generate_candidates_from_pce(
    pce_target,
    n_candidates=1000,
    z_clip=6.0,
    x_temp=1.3,
    n_x_per_y=60,
    seed=0,
):
    model_x, p2y, meta = load_generator()

    torch.manual_seed(int(seed))
    n_x_per_y = max(1, int(n_x_per_y))
    n_y = max(1, int(np.ceil(n_candidates / n_x_per_y)))

    yb_df = sample_ybase_from_pce(
        pce_target=pce_target,
        n=n_y,
        z_clip=z_clip,
        p2y=p2y,
        meta=meta
    )

    y_scaler = meta["y_scaler"]
    x_scaler_gen = meta["x_scaler_gen"]
    x_cols_gen_log = meta["x_cols_gen_log"]
    y_base_cols = meta["y_base_cols"]
    log_spec = meta["log_spec"]
    props = meta["props"]

    y_raw = yb_df[y_base_cols].to_numpy(np.float32)
    y_n = y_scaler.transform(y_raw).astype(np.float32)
    y_t = torch.from_numpy(y_n).to(DEVICE)

    y_rep = y_t.repeat_interleave(n_x_per_y, dim=0)
    n_total = y_rep.shape[0]

    z = torch.randn(n_total, model_x.mu.out_features, device=DEVICE)
    z = torch.clamp(z, -z_clip, z_clip)

    with torch.no_grad():
        x_gen_n = model_x.decode(z, y_rep)

        if float(x_temp) != 1.0:
            x_gen_n = float(x_temp) * x_gen_n

    x_raw = x_scaler_gen.inverse_transform(
        x_gen_n.cpu().numpy()
    ).astype(np.float32)

    x_df = pd.DataFrame(
        x_raw,
        columns=x_cols_gen_log
    )

    x_df = restore_from_log_cols(x_df, log_spec)
    x_df = decode_u_to_physical(x_df)
    x_df = normalize_generated_column_names(x_df)
    x_df = enforce_physical_constraints(x_df)
    x_df = clip_and_renorm_composition(x_df)
    x_df = add_ie_radius_and_tolerance_factor(
        x_df,
        props,
        rB=1.19
    )

    y_rep_raw = y_scaler.inverse_transform(
        y_rep.cpu().numpy()
    ).astype(np.float32)

    y_df = pd.DataFrame(
        y_rep_raw,
        columns=y_base_cols
    )

    pvk = y_df["PVK Jsc"].to_numpy()
    si = y_df["silicon Jsc"].to_numpy()
    ff = y_df["FF"].to_numpy()
    voc = y_df["Voc"].to_numpy()

    ff_is_percent = meta["ff_is_percent"]

    y_df["mismatch"] = np.abs(si - pvk)
    y_df["total Jsc"] = np.minimum(si, pvk)

    if ff_is_percent:
        y_df["PCE_phys"] = voc * y_df["total Jsc"] * (ff / 100.0)
    else:
        y_df["PCE_phys"] = voc * y_df["total Jsc"] * ff

    y_df["PCE_target"] = float(pce_target)

    out = pd.concat(
        [
            y_df.reset_index(drop=True),
            x_df.reset_index(drop=True)
        ],
        axis=1
    )

    out = out.head(int(n_candidates)).reset_index(drop=True)

    return out


def generate_candidates_from_jsc(
    jsc_target,
    n_candidates=1000,
    z_clip=6.0,
    x_temp=1.3,
    n_x_per_y=60,
    seed=0,
):
    model_x, j2y, meta = load_j2y_generator()
    torch.manual_seed(int(seed))
    n_x_per_y = max(1, int(n_x_per_y))
    n_y = max(1, int(np.ceil(n_candidates / n_x_per_y)))

    target_input = np.array([[float(jsc_target)]], dtype=np.float32)
    target_normalized = meta["jsc_scaler"].transform(
        target_input
    ).astype(np.float32)
    target_tensor = torch.from_numpy(target_normalized).to(DEVICE).repeat(n_y, 1)

    latent_y = torch.clamp(
        torch.randn(n_y, j2y.mu.out_features, device=DEVICE),
        -z_clip,
        z_clip,
    )
    with torch.no_grad():
        y_normalized = j2y.decode(latent_y, target_tensor)
    y_raw = meta["y_scaler"].inverse_transform(
        y_normalized.cpu().numpy()
    ).astype(np.float32)

    y_tensor = y_normalized.repeat_interleave(n_x_per_y, dim=0)
    latent_x = torch.clamp(
        torch.randn(
            y_tensor.shape[0],
            model_x.mu.out_features,
            device=DEVICE,
        ),
        -z_clip,
        z_clip,
    )
    with torch.no_grad():
        x_normalized = model_x.decode(latent_x, y_tensor)
        if float(x_temp) != 1.0:
            x_normalized = float(x_temp) * x_normalized

    x_raw = meta["x_scaler_gen"].inverse_transform(
        x_normalized.cpu().numpy()
    ).astype(np.float32)
    x_df = pd.DataFrame(x_raw, columns=meta["x_cols_gen_log"])
    x_df = restore_from_log_cols(x_df, meta["log_spec"])
    x_df = decode_u_to_physical(x_df)
    x_df = normalize_generated_column_names(x_df)
    x_df = enforce_physical_constraints(x_df)
    x_df = clip_and_renorm_composition(x_df)
    x_df = add_ie_radius_and_tolerance_factor(
        x_df,
        meta["props"],
        rB=1.19,
    )

    repeated_y = np.repeat(y_raw, n_x_per_y, axis=0)
    y_df = pd.DataFrame(repeated_y, columns=meta["y_base_cols"])
    y_df["mismatch"] = np.abs(y_df["silicon Jsc"] - y_df["PVK Jsc"])
    y_df["total Jsc"] = np.minimum(y_df["silicon Jsc"], y_df["PVK Jsc"])
    ff_term = y_df["FF"] / 100.0 if meta["ff_is_percent"] else y_df["FF"]
    y_df["PCE_phys"] = y_df["Voc"] * y_df["total Jsc"] * ff_term
    y_df["Jsc_target"] = float(jsc_target)

    return pd.concat(
        [y_df.reset_index(drop=True), x_df.reset_index(drop=True)],
        axis=1,
    ).head(int(n_candidates)).reset_index(drop=True)

def align_forward_columns(d, x_cols_fwd):
    d = d.copy()

    rename_map = {
        "Bottom silicon 2 Thickness": "Bottom silicon 2 thickness",
        "Bottom silicon 1 thickness": "Bottom silicon 1 Thickness",
        "Perovskite Thickness": "perovskite Thickness",
        "perovskite thickness": "perovskite Thickness",
        "perovskite_bandgap": "perovskite band gap",
        "perovskite_thickness": "perovskite Thickness",
        "I": "I  ",
        "Cl": "Cl ",
    }

    for old, new in rename_map.items():
        if old in d.columns and new not in d.columns:
            d = d.rename(columns={old: new})

    # 공백 제거 기준으로 한 번 더 보정
    norm_to_real = {
        str(c).strip().lower().replace(" ", "").replace("_", ""): c
        for c in d.columns
    }

    for target_col in x_cols_fwd:
        if target_col in d.columns:
            continue

        key = str(target_col).strip().lower().replace(" ", "").replace("_", "")

        if key in norm_to_real:
            d[target_col] = d[norm_to_real[key]]

    return d


    # 2. 그래도 없으면 비슷한 컬럼명 출력
    similar_cols = [
        c for c in d.columns
        if ("bottom" in str(c).lower()) or ("silicon" in str(c).lower())
    ]

    print("Bottom/silicon 관련 현재 컬럼:")
    print(similar_cols)

    # 3. 최후 fallback
    # 노트북에서는 원래 생성되어야 하므로 임시 보정입니다.
    if "Bottom silicon 1 Thickness" in d.columns:
        d[target] = d["Bottom silicon 1 Thickness"]
        print("WARNING: Bottom silicon 2 thickness가 없어 Bottom silicon 1 Thickness 값으로 대체했습니다.")
    else:
        d[target] = 0.0
        print("WARNING: Bottom silicon 2 thickness가 없어 0.0으로 대체했습니다.")

    return d

def predict_with_forward(candidates, filename, model_label):
    pack = joblib.load(os.path.join(MODEL_DIR, filename))

    ensemble = pack["ensemble"]
    x_scaler_fwd = pack["x_scaler_fwd"]
    x_cols_fwd = pack["x_cols_fwd"]
    props = pack["props"]
    ff_is_percent = pack["ff_is_percent"]

    d = candidates.copy()

    d = align_forward_columns(d, x_cols_fwd)

    if not set(x_cols_fwd).issubset(d.columns):
        d = add_ie_radius_and_tolerance_factor(
            d,
            props,
            rB=1.19
        )

    d = align_forward_columns(d, x_cols_fwd)
    

    missing_cols = [
        c for c in x_cols_fwd
        if c not in d.columns
    ]

    if len(missing_cols) > 0:
        print("현재 candidates 컬럼:")
        print(d.columns.tolist())

        print("forward model에서 필요한데 없는 컬럼:")
        print(missing_cols)

        raise KeyError(
            "Forward model 입력 컬럼이 부족합니다: "
            + str(missing_cols)
        )

    X = d[x_cols_fwd].to_numpy(np.float32)
    Xn = x_scaler_fwd.transform(X).astype(np.float32)

    fin = np.isfinite(Xn).all(axis=1)

    d = d.loc[fin].reset_index(drop=True)
    Xn = Xn[fin]

    voc_preds = []
    ff_preds = []
    pvk_preds = []
    si_preds = []
    pce_preds = []
    knn_dists = []
    knn_thrs = []

    for fm in ensemble["fold_models"]:
        voc_fold = fm["Voc"].predict(Xn).astype(np.float64)
        ff_fold = fm["FF"].predict(Xn).astype(np.float64)
        pvk_fold = fm["PVK Jsc"].predict(Xn).astype(np.float64)
        si_fold = fm["silicon Jsc"].predict(Xn).astype(np.float64)

        total_jsc_fold = np.minimum(
            pvk_fold,
            si_fold
        )

        if ff_is_percent:
            pce_fold = voc_fold * total_jsc_fold * (ff_fold / 100.0)
        else:
            pce_fold = voc_fold * total_jsc_fold * ff_fold

        dprop, _ = fm["knn"].kneighbors(Xn)

        knn_fold = dprop.mean(axis=1).astype(np.float64)
        thr_fold = np.full(
            len(Xn),
            float(fm["knn_thr"]),
            dtype=np.float64
        )

        voc_preds.append(voc_fold)
        ff_preds.append(ff_fold)
        pvk_preds.append(pvk_fold)
        si_preds.append(si_fold)
        pce_preds.append(pce_fold)
        knn_dists.append(knn_fold)
        knn_thrs.append(thr_fold)

    voc_preds = np.column_stack(voc_preds)
    ff_preds = np.column_stack(ff_preds)
    pvk_preds = np.column_stack(pvk_preds)
    si_preds = np.column_stack(si_preds)
    pce_preds = np.column_stack(pce_preds)
    knn_dists = np.column_stack(knn_dists)
    knn_thrs = np.column_stack(knn_thrs)

    result = d.copy()

    result[f"Voc_pred_{model_label}"] = voc_preds.mean(axis=1)
    result[f"FF_pred_{model_label}"] = ff_preds.mean(axis=1)
    result[f"PVK_Jsc_pred_{model_label}"] = pvk_preds.mean(axis=1)
    result[f"Si_Jsc_pred_{model_label}"] = si_preds.mean(axis=1)

    result[f"PCE_pred_{model_label}"] = pce_preds.mean(axis=1)
    result[f"PCE_std_{model_label}"] = pce_preds.std(axis=1)
    total_jsc_folds = np.minimum(pvk_preds, si_preds)
    result[f"total_Jsc_std_{model_label}"] = total_jsc_folds.std(axis=1)

    result[f"total_Jsc_pred_{model_label}"] = np.minimum(
        pvk_preds.mean(axis=1),
        si_preds.mean(axis=1)
    )

    result[f"mismatch_pred_{model_label}"] = np.abs(
        si_preds.mean(axis=1) - pvk_preds.mean(axis=1)
    )

    ood_ratio = knn_dists / np.clip(
        knn_thrs,
        1e-12,
        None
    )

    result[f"ood_ratio_{model_label}"] = ood_ratio.mean(axis=1)

    keep_cols = [
        c for c in result.columns
        if c in candidates.columns
        or c.endswith(f"_{model_label}")
    ]

    return result[keep_cols]


def attach_model_comparison(candidates):
    compared = candidates.copy()
    model_files = {
        "HGB": "hgb_forward.pkl",
        "XGB": "xgb_forward.pkl",
        "RF": "rf_forward.pkl",
    }
    for label, filename in model_files.items():
        prediction = predict_with_forward(compared, filename, label)
        compared[f"PCE_compare_{label}"] = prediction[f"PCE_pred_{label}"].to_numpy()
        compared[f"PCE_std_compare_{label}"] = prediction[
            f"PCE_std_{label}"
        ].to_numpy()
        compared[f"Jsc_compare_{label}"] = prediction[
            f"total_Jsc_pred_{label}"
        ].to_numpy()
        compared[f"Jsc_std_compare_{label}"] = prediction[
            f"total_Jsc_std_{label}"
        ].to_numpy()

    compared["PCE_model_spread"] = (
        compared[["PCE_compare_HGB", "PCE_compare_XGB", "PCE_compare_RF"]]
        .max(axis=1)
        .sub(
            compared[
                ["PCE_compare_HGB", "PCE_compare_XGB", "PCE_compare_RF"]
            ].min(axis=1)
        )
    )
    compared["Jsc_model_spread"] = (
        compared[["Jsc_compare_HGB", "Jsc_compare_XGB", "Jsc_compare_RF"]]
        .max(axis=1)
        .sub(
            compared[
                ["Jsc_compare_HGB", "Jsc_compare_XGB", "Jsc_compare_RF"]
            ].min(axis=1)
        )
    )
    return compared


def apply_fixed_constraints(candidates, constraints, props):
    fixed = candidates.copy()
    composition_groups = [
        ["Cs", "FA", "MA"],
        ["I  ", "Br", "Cl "],
    ]

    for constraint in constraints:
        if constraint.get("operator") != "fixed":
            continue
        column = constraint["column"]
        if column not in fixed.columns:
            continue
        value = float(constraint["value"])

        group = next(
            (columns for columns in composition_groups if column in columns),
            None,
        )
        if group is None:
            fixed[column] = value
            continue

        value = float(np.clip(value, 0.0, 1.0))
        other_columns = [item for item in group if item != column]
        other_sum = fixed[other_columns].sum(axis=1)
        zero_mask = other_sum <= 0.0
        fixed[column] = value
        fixed.loc[~zero_mask, other_columns] = (
            fixed.loc[~zero_mask, other_columns]
            .div(other_sum.loc[~zero_mask], axis=0)
            * (1.0 - value)
        )
        fixed.loc[zero_mask, other_columns] = (1.0 - value) / len(other_columns)

    fixed = enforce_physical_constraints(fixed)
    fixed = add_ie_radius_and_tolerance_factor(fixed, props, rB=1.19)
    return fixed


def recommend_structures(
    target_pce,
    n_candidates=1000,
    top_k=10,
    model_name="HGB",
    mismatch_max=0.4,
    require_in_distribution=True,
    seed=0,
    constraints=None,
    objective="max_jsc",
):
    candidates = generate_candidates_from_pce(
        pce_target=target_pce,
        n_candidates=n_candidates,
        seed=seed,
    )

    model_name = str(model_name).upper()
    model_files = {
        "RF": "rf_forward.pkl",
        "HGB": "hgb_forward.pkl",
        "XGB": "xgb_forward.pkl",
    }
    if model_name not in model_files:
        raise ValueError(f"Unknown model: {model_name}")

    constraints = constraints or []
    model_pack = joblib.load(
        os.path.join(MODEL_DIR, model_files[model_name])
    )
    candidates = apply_fixed_constraints(
        candidates,
        constraints,
        model_pack["props"],
    )

    predicted = predict_with_forward(
        candidates,
        model_files[model_name],
        model_name,
    )
    merged = predicted.copy()

    merged["PCE_pred"] = merged[f"PCE_pred_{model_name}"]
    merged["PCE_pred_std"] = merged[f"PCE_std_{model_name}"]
    merged["PCE_abs_err"] = np.abs(merged["PCE_pred"] - float(target_pce))
    merged["total_Jsc_pred"] = merged[f"total_Jsc_pred_{model_name}"]
    merged["mismatch_pred"] = merged[f"mismatch_pred_{model_name}"]
    merged["ood_ratio_mean"] = merged[f"ood_ratio_{model_name}"]

    merged["score"] = (
        merged["PCE_abs_err"]
        + 0.15 * merged["ood_ratio_mean"]
        + 0.10 * merged["PCE_pred_std"]
    )

    pass_mask = np.ones(len(merged), dtype=bool)
    if require_in_distribution:
        pass_mask &= merged["ood_ratio_mean"].to_numpy() <= 1.0
    if mismatch_max is not None:
        pass_mask &= merged["mismatch_pred"].to_numpy() <= float(mismatch_max)

    merged["pass"] = pass_mask
    merged = merged.loc[merged["pass"]].copy()

    merged["constraint_penalty"] = 0.0
    for constraint in constraints:
        column = constraint["column"]
        if column not in merged.columns:
            continue
        value = float(constraint["value"])
        tolerance = max(float(constraint["tolerance"]), 1e-12)
        values = pd.to_numeric(merged[column], errors="coerce")
        operator = constraint["operator"]
        if operator == "fixed":
            penalty = np.abs(values - value) / tolerance
        elif operator == "max":
            penalty = np.maximum(0.0, values - value) / tolerance
        elif operator == "min":
            penalty = np.maximum(0.0, value - values) / tolerance
        else:
            penalty = np.maximum(
                0.0,
                np.abs(values - value) - tolerance,
            ) / tolerance
        merged["constraint_penalty"] += np.asarray(penalty, dtype=np.float64)

    if constraints:
        sort_columns = [
            "constraint_penalty",
            "total_Jsc_pred",
            "PCE_abs_err",
            "score",
        ]
        ascending = [True, False, True, True]
    elif objective == "max_jsc":
        sort_columns = ["total_Jsc_pred", "PCE_abs_err", "score"]
        ascending = [False, True, True]
    else:
        sort_columns = ["score", "total_Jsc_pred"]
        ascending = [True, False]

    merged = merged.sort_values(
        sort_columns,
        ascending=ascending,
    ).reset_index(drop=True)

    top = merged.head(int(top_k)).copy()
    top = attach_model_comparison(top)
    top.insert(0, "Rank", np.arange(1, len(top) + 1))

    display_cols = [
        "Rank",
        "Top pyramid height",
        "Top pyramid angle",
        "silicon thickness",
        "ETL Thickness",
        "perovskite band gap",
        "Cs",
        "FA",
        "MA",
        "Pb  ",
        "I  ",
        "Br",
        "Cl ",
        "perovskite Thickness",
        "HTL thickness",
        "Bottom pyramid height",
        "Bottom pyramid angle",
        "Bottom silicon 1 Thickness",
        "Bottom silicon 2 thickness",
        "PVK J01",
        "PVK m1",
        "PVK Rsh",
        "PVK Rs",
        "Silicon J01",
        "Silicon m1",
        "Silicon Rsh",
        "Silicon Rs",
        "PCE_target",
        "PCE_pred",
        "PCE_abs_err",
        "PCE_pred_std",
        "total_Jsc_pred",
        "mismatch_pred",
        "ood_ratio_mean",
        "score",
        "constraint_penalty",
        "PCE_compare_HGB",
        "PCE_std_compare_HGB",
        "PCE_compare_XGB",
        "PCE_std_compare_XGB",
        "PCE_compare_RF",
        "PCE_std_compare_RF",
        "PCE_model_spread",
        "Jsc_compare_HGB",
        "Jsc_std_compare_HGB",
        "Jsc_compare_XGB",
        "Jsc_std_compare_XGB",
        "Jsc_compare_RF",
        "Jsc_std_compare_RF",
        "Jsc_model_spread",
        f"Voc_pred_{model_name}",
        f"FF_pred_{model_name}",
        f"PVK_Jsc_pred_{model_name}",
        f"Si_Jsc_pred_{model_name}",
    ]

    display_cols = [c for c in display_cols if c in top.columns]

    return top[display_cols]


def recommend_structures_from_jsc(
    target_jsc,
    n_candidates=1000,
    top_k=10,
    model_name="HGB",
    mismatch_max=0.4,
    require_in_distribution=True,
    seed=0,
    constraints=None,
):
    candidates = generate_candidates_from_jsc(
        jsc_target=target_jsc,
        n_candidates=n_candidates,
        seed=seed,
    )
    model_name = str(model_name).upper()
    model_files = {
        "RF": "rf_forward.pkl",
        "HGB": "hgb_forward.pkl",
        "XGB": "xgb_forward.pkl",
    }
    if model_name not in model_files:
        raise ValueError(f"Unknown model: {model_name}")

    constraints = constraints or []
    model_pack = joblib.load(os.path.join(MODEL_DIR, model_files[model_name]))
    candidates = apply_fixed_constraints(
        candidates,
        constraints,
        model_pack["props"],
    )
    result = predict_with_forward(
        candidates,
        model_files[model_name],
        model_name,
    )

    result["PCE_pred"] = result[f"PCE_pred_{model_name}"]
    result["PCE_pred_std"] = result[f"PCE_std_{model_name}"]
    result["total_Jsc_pred"] = result[f"total_Jsc_pred_{model_name}"]
    result["total_Jsc_pred_std"] = result[f"total_Jsc_std_{model_name}"]
    result["total_Jsc_abs_err"] = np.abs(
        result["total_Jsc_pred"] - float(target_jsc)
    )
    result["mismatch_pred"] = result[f"mismatch_pred_{model_name}"]
    result["ood_ratio_mean"] = result[f"ood_ratio_{model_name}"]
    result["score"] = (
        result["total_Jsc_abs_err"]
        + 0.15 * result["ood_ratio_mean"]
        + 0.10 * result["total_Jsc_pred_std"]
    )

    pass_mask = np.ones(len(result), dtype=bool)
    if require_in_distribution:
        pass_mask &= result["ood_ratio_mean"].to_numpy() <= 1.0
    if mismatch_max is not None:
        pass_mask &= result["mismatch_pred"].to_numpy() <= float(mismatch_max)
    result = result.loc[pass_mask].copy()

    result["constraint_penalty"] = 0.0
    for constraint in constraints:
        column = constraint["column"]
        if column not in result.columns:
            continue
        value = float(constraint["value"])
        tolerance = max(float(constraint["tolerance"]), 1e-12)
        values = pd.to_numeric(result[column], errors="coerce")
        operator = constraint["operator"]
        if operator == "fixed":
            penalty = np.abs(values - value) / tolerance
        elif operator == "max":
            penalty = np.maximum(0.0, values - value) / tolerance
        elif operator == "min":
            penalty = np.maximum(0.0, value - values) / tolerance
        else:
            penalty = np.maximum(
                0.0,
                np.abs(values - value) - tolerance,
            ) / tolerance
        result["constraint_penalty"] += np.asarray(penalty, dtype=np.float64)

    result = result.sort_values(
        ["constraint_penalty", "total_Jsc_abs_err", "score", "PCE_pred"],
        ascending=[True, True, True, False],
    ).head(int(top_k)).reset_index(drop=True)
    result = attach_model_comparison(result)
    result.insert(0, "Rank", np.arange(1, len(result) + 1))

    display_cols = [
        "Rank",
        "Top pyramid height",
        "Top pyramid angle",
        "silicon thickness",
        "ETL Thickness",
        "perovskite band gap",
        "Cs",
        "FA",
        "MA",
        "Pb  ",
        "I  ",
        "Br",
        "Cl ",
        "perovskite Thickness",
        "HTL thickness",
        "Bottom pyramid height",
        "Bottom pyramid angle",
        "Bottom silicon 1 Thickness",
        "Bottom silicon 2 thickness",
        "Jsc_target",
        "total_Jsc_pred",
        "total_Jsc_abs_err",
        "total_Jsc_pred_std",
        "PCE_pred",
        "mismatch_pred",
        "ood_ratio_mean",
        "score",
        "constraint_penalty",
        "PCE_compare_HGB",
        "PCE_std_compare_HGB",
        "PCE_compare_XGB",
        "PCE_std_compare_XGB",
        "PCE_compare_RF",
        "PCE_std_compare_RF",
        "PCE_model_spread",
        "Jsc_compare_HGB",
        "Jsc_std_compare_HGB",
        "Jsc_compare_XGB",
        "Jsc_std_compare_XGB",
        "Jsc_compare_RF",
        "Jsc_std_compare_RF",
        "Jsc_model_spread",
        f"Voc_pred_{model_name}",
        f"FF_pred_{model_name}",
        f"PVK_Jsc_pred_{model_name}",
        f"Si_Jsc_pred_{model_name}",
    ]
    return result[[column for column in display_cols if column in result.columns]]
