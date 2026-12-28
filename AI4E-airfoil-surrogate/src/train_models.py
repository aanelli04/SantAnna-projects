"""Train separate lift and drag surrogates on the Zenodo wind-airfoil polars."""
from __future__ import annotations

import json
import math
import re
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
SEED = 42
N_GEOM = 32
torch.manual_seed(SEED)
np.random.seed(SEED)


def geom_features(content: str) -> np.ndarray:
    xy = pd.read_csv(pd.io.common.StringIO(content), sep=r"\s+|\t", engine="python")
    xy.columns = [c.strip().upper() for c in xy.columns]
    x, y = xy["X"].to_numpy(float), xy["Y"].to_numpy(float)
    le = int(np.argmin(x))
    result = []
    for side in (slice(0, le + 1), slice(le, len(x))):
        xs, ys = x[side], y[side]
        order = np.argsort(xs)
        grid = np.linspace(0, 1, N_GEOM)
        result.extend(np.interp(grid, xs[order], ys[order]))
    return np.asarray(result, dtype=np.float32)


def parse_re(token: str) -> float:
    # In this repository's filename convention, e is the decimal separator
    # when followed by M (e.g. Re2e5M means 2.5 million).
    token = token.removesuffix("M").replace("e", ".")
    return float(token) * 1e6


def build_dataframe() -> pd.DataFrame:
    geometry = {}
    with zipfile.ZipFile(DATA / "GEOMETRY.zip") as z:
        for name in z.namelist():
            if name.endswith(".txt"):
                geometry[Path(name).stem] = geom_features(z.read(name).decode("utf-8"))
    rows = []
    with zipfile.ZipFile(DATA / "BLENDED_COEFFICIENTS.zip") as z:
        for name in z.namelist():
            if not name.endswith(".dat"):
                continue
            stem = Path(name).stem.removesuffix("_BLENDED")
            match = re.fullmatch(r"(.+)_Ma([0-9]+e[0-9]+)_Re([0-9]+(?:e[0-9]+)?M)", stem)
            if not match:
                raise ValueError(f"Unrecognized polar filename: {name}")
            foil, ma_token, re_token = match.groups()
            mach = float(ma_token.replace("e", "."))
            re_num = parse_re(re_token)
            lines = z.read(name).decode("utf-8").splitlines()
            data = []
            in_table = False
            for line in lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("!"):
                    if stripped.startswith("!    (deg)"):
                        in_table = True
                    continue
                if in_table:
                    try:
                        values = [float(v) for v in stripped.split()]
                    except ValueError:
                        continue
                    if len(values) >= 4:
                        data.append(values[:4])
            if foil not in geometry:
                raise ValueError(f"Missing geometry: {foil}")
            geom = geometry[foil]
            for alpha, cl, cd, _cm in data:
                rows.append({"airfoil": foil, "alpha_deg": alpha, "mach": mach,
                             "log10_re": math.log10(re_num), "cl": cl, "cd": cd,
                             **{f"geom_{i:02d}": v for i, v in enumerate(geom)}})
    return pd.DataFrame(rows)


class MLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 64),
                                 nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


def main():
    OUT.mkdir(exist_ok=True)
    df = build_dataframe()
    # Restrict to a compact pre-stall operating window for a first surrogate.
    df = df[df.alpha_deg.between(-5, 12)].reset_index(drop=True)
    groups = sorted(df.airfoil.unique())
    rng = np.random.default_rng(SEED)
    rng.shuffle(groups)
    n_test = max(2, round(len(groups) * 0.2))
    n_val = max(2, round(len(groups) * 0.2))
    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test:n_test + n_val])
    train_groups = set(groups[n_test + n_val:])
    split = np.where(df.airfoil.isin(test_groups), "test",
                     np.where(df.airfoil.isin(val_groups), "validation", "train"))
    df["split"] = split
    feature_cols = ["alpha_deg", "mach", "log10_re"] + [f"geom_{i:02d}" for i in range(2*N_GEOM)]
    train_mask = df.split.eq("train").to_numpy()
    val_mask = df.split.eq("validation").to_numpy()
    test_mask = df.split.eq("test").to_numpy()
    scaler = StandardScaler().fit(df.loc[train_mask, feature_cols])
    X = scaler.transform(df[feature_cols]).astype(np.float32)
    df.to_csv(OUT / "dataset.csv", index=False)
    metrics = {"n_samples": len(df), "n_airfoils": len(groups), "seed": SEED,
               "split_by_airfoil": {"train": sorted(train_groups), "validation": sorted(val_groups), "test": sorted(test_groups)},
               "models": {}}
    predictions = df.loc[test_mask, ["airfoil", "alpha_deg", "mach", "log10_re", "cl", "cd"]].copy()
    for target in ("cl", "cd"):
        y_scaler = StandardScaler().fit(df.loc[train_mask, [target]])
        y = y_scaler.transform(df[[target]]).astype(np.float32).ravel()
        model = MLP(X.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        train_loader = DataLoader(TensorDataset(torch.from_numpy(X[train_mask]), torch.from_numpy(y[train_mask, None])),
                                  batch_size=512, shuffle=True)
        Xt, yt = torch.from_numpy(X[val_mask]), torch.from_numpy(y[val_mask, None])
        best_val, best_state, stale = float("inf"), None, 0
        history = {"train": [], "validation": []}
        for epoch in range(300):
            model.train()
            losses = []
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(Xt), yt).item()
            history["train"].append(float(np.mean(losses)))
            history["validation"].append(float(val_loss))
            if val_loss < best_val - 1e-5:
                best_val, stale = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= 25:
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred_scaled = model(torch.from_numpy(X[test_mask])).numpy()
        pred = y_scaler.inverse_transform(pred_scaled).ravel()
        truth = df.loc[test_mask, target].to_numpy()
        predictions[f"{target}_pred"] = pred
        metrics["models"][target] = {"architecture": "MLP 67-128-64-1, ReLU; independent per target",
                                     "best_epoch": int(np.argmin(history["validation"]) + 1),
                                     "test_mae": float(mean_absolute_error(truth, pred)),
                                     "test_rmse": float(mean_squared_error(truth, pred)**0.5),
                                     "test_r2": float(r2_score(truth, pred))}
        torch.save({"state_dict": model.state_dict(), "feature_cols": feature_cols,
                    "x_mean": scaler.mean_.tolist(), "x_scale": scaler.scale_.tolist(),
                    "y_mean": float(y_scaler.mean_[0]), "y_scale": float(y_scaler.scale_[0]),
                    "target": target}, OUT / f"{target}_model.pt")
        plt.figure(figsize=(6, 4))
        plt.plot(history["train"], label="Train")
        plt.plot(history["validation"], label="Validation")
        plt.xlabel("Epoca"); plt.ylabel("MSE (target standardizzato)"); plt.title(f"Loss - {target.upper()}")
        plt.legend(); plt.tight_layout(); plt.savefig(OUT / f"loss_{target}.png", dpi=180); plt.close()
        plt.figure(figsize=(5, 5))
        plt.scatter(truth, pred, s=7, alpha=.4)
        lo, hi = min(truth.min(), pred.min()), max(truth.max(), pred.max())
        plt.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        plt.xlabel(f"{target.upper()} reale"); plt.ylabel(f"{target.upper()} predetto")
        plt.title(f"Test per profili mai visti - {target.upper()}"); plt.tight_layout()
        plt.savefig(OUT / f"parity_{target}.png", dpi=180); plt.close()
    predictions.to_csv(OUT / "test_predictions.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
