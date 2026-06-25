from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from rebuild_forward_models import load_training_data
from src.model_defs import CondVAE_YgivenP


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATABASE_PATH = BASE_DIR / "data" / "Database.xlsx"
DEVICE = torch.device("cpu")


def kl_div(mu, logvar):
    return 0.5 * torch.mean(
        torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=1)
    )


def train_j2y():
    torch.manual_seed(0)
    np.random.seed(0)

    meta = joblib.load(MODEL_DIR / "generator_meta.pkl")
    generator_checkpoint = torch.load(
        MODEL_DIR / "generator_models.pt",
        map_location=DEVICE,
        weights_only=False,
    )
    forward_template = joblib.load(MODEL_DIR / "hgb_forward.pkl")
    df = load_training_data(DATABASE_PATH, forward_template)

    y_columns = meta["y_base_cols"]
    y_raw = df[y_columns].to_numpy(np.float32)
    y_normalized = meta["y_scaler"].transform(y_raw).astype(np.float32)

    total_jsc = np.minimum(
        df["PVK Jsc"].to_numpy(np.float32),
        df["silicon Jsc"].to_numpy(np.float32),
    ).reshape(-1, 1)
    jsc_scaler = StandardScaler().fit(total_jsc)
    jsc_normalized = jsc_scaler.transform(total_jsc).astype(np.float32)

    dataset = TensorDataset(
        torch.from_numpy(jsc_normalized),
        torch.from_numpy(y_normalized),
    )
    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(0),
    )

    model = CondVAE_YgivenP(
        p_dim=1,
        y_dim=len(y_columns),
        z_dim=int(generator_checkpoint["p2y_z_dim"]),
        h=int(generator_checkpoint.get("hidden_dim", 128)),
        voc_min=generator_checkpoint["voc_min"],
        voc_max=generator_checkpoint["voc_max"],
        ff_min=generator_checkpoint["ff_min"],
        ff_max=generator_checkpoint["ff_max"],
        pvk_min=generator_checkpoint["pvk_min"],
        pvk_max=generator_checkpoint["pvk_max"],
        si_min=generator_checkpoint["si_min"],
        si_max=generator_checkpoint["si_max"],
        y_mean=meta["y_scaler"].mean_,
        y_scale=meta["y_scaler"].scale_,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    rec_weights = torch.tensor(
        [1.0, 1.5, 1.2, 1.5],
        dtype=torch.float32,
        device=DEVICE,
    )
    jsc_std = torch.tensor(
        float(np.std(total_jsc)),
        dtype=torch.float32,
        device=DEVICE,
    )
    target_mean = torch.tensor(
        jsc_scaler.mean_,
        dtype=torch.float32,
        device=DEVICE,
    )
    target_scale = torch.tensor(
        jsc_scaler.scale_,
        dtype=torch.float32,
        device=DEVICE,
    )

    for epoch in range(1, 121):
        model.train()
        losses = []
        if epoch <= 20:
            lambda_jsc = 0.0
        elif epoch <= 60:
            lambda_jsc = 0.05 * (epoch - 20) / 40
        else:
            lambda_jsc = 0.05

        for target_batch, y_batch in loader:
            target_batch = target_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            prediction, mu, logvar = model(target_batch, y_batch)

            reconstruction = (
                ((prediction - y_batch) ** 2) * rec_weights.view(1, -1)
            ).mean()
            kl = kl_div(mu, logvar)
            raw_y = prediction * model.y_scale + model.y_mean
            predicted_total = torch.minimum(raw_y[:, 2], raw_y[:, 3])
            raw_target = (
                target_batch * target_scale + target_mean
            ).view(-1)
            target_loss = torch.mean(
                ((predicted_total - raw_target) / (jsc_std + 1e-8)) ** 2
            )
            loss = reconstruction + kl + lambda_jsc * target_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        if epoch % 20 == 0:
            print(
                f"J2Y epoch {epoch:03d} | "
                f"loss={np.mean(losses):.4f} | lambda={lambda_jsc:.4f}"
            )

    j2y_checkpoint = {
        **generator_checkpoint,
        "p2y_state_dict": model.state_dict(),
        "target_type": "JSC",
    }
    j2y_meta = {
        **meta,
        "jsc_scaler": jsc_scaler,
        "target_name": "total Jsc",
        "training_rows": int(len(df)),
    }
    torch.save(j2y_checkpoint, MODEL_DIR / "j2y_generator_models.pt")
    joblib.dump(j2y_meta, MODEL_DIR / "j2y_generator_meta.pkl")
    print(
        "Saved J2Y generator:",
        MODEL_DIR / "j2y_generator_models.pt",
        f"({len(df)} rows)",
    )


if __name__ == "__main__":
    train_j2y()
