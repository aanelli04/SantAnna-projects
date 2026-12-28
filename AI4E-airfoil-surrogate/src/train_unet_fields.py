"""Small 2D U-Net experiment on the PINNeAPPle airfoil RANS fields."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "unet_fields"
OUT = ROOT / "outputs" / "unet"
SEED = 42
H, W = 88, 228  # Published O-grid order: j * 228 + i.
FIELDS = ("Ux", "Uy", "p")


def read_npz(path: Path, prefix: str):
    z = np.load(path, allow_pickle=False)
    return {name: z[f"{prefix}__{name}"] for name in
            ("Ux", "Uy", "p", "x", "y", "alpha_deg", "shape_id", "status")}


def concat_shards():
    parts = [read_npz(path, "train") for path in sorted(DATA.glob("train-*.npz"))]
    names = parts[0].keys()
    train = {k: np.concatenate([p[k] for p in parts], axis=0) for k in names}
    test = read_npz(DATA / "test.npz", "test")
    return train, test


def good_cases(data):
    # Exclude unsteady and only approximately converged snapshots.
    mask = data["status"] == "converged"
    return {k: v[mask] for k, v in data.items()}


def make_inputs(data, alpha_mean, alpha_std):
    n = len(data["alpha_deg"])
    x = data["x"].reshape(n, H, W) / 200.0
    y = data["y"].reshape(n, H, W) / 200.0
    a = ((data["alpha_deg"] - alpha_mean) / alpha_std)[:, None, None]
    a = np.broadcast_to(a, (n, H, W))
    return np.stack((x, y, a), axis=1).astype(np.float32)


def make_targets(data):
    return np.stack([data[k].reshape(-1, H, W) for k in FIELDS], axis=1).astype(np.float32)


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True),
    )


class UNet2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = conv_block(3, 8)
        self.e2 = conv_block(8, 16)
        self.e3 = conv_block(16, 32)
        self.mid = conv_block(32, 64)
        self.d3 = conv_block(64 + 32, 32)
        self.d2 = conv_block(32 + 16, 16)
        self.d1 = conv_block(16 + 8, 8)
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Conv2d(8, 3, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.e3(self.pool(b))
        d = self.mid(self.pool(c))
        u = F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d3(torch.cat((u, c), dim=1))
        u = F.interpolate(u, size=b.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d2(torch.cat((u, b), dim=1))
        u = F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d1(torch.cat((u, a), dim=1))
        return self.out(u)


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    OUT.mkdir(parents=True, exist_ok=True)
    train_all, test_all = concat_shards()
    train_all, test_all = good_cases(train_all), good_cases(test_all)

    # Validation is split by geometry from the official training partition.
    shapes = np.unique(train_all["shape_id"])
    rng = np.random.default_rng(SEED)
    rng.shuffle(shapes)
    n_val = max(1, round(len(shapes) * 0.18))
    val_shapes = set(shapes[:n_val])
    val_mask = np.isin(train_all["shape_id"], list(val_shapes))
    tr_mask = ~val_mask
    train = {k: v[tr_mask] for k, v in train_all.items()}
    val = {k: v[val_mask] for k, v in train_all.items()}
    test = test_all  # Official split holds out airfoil geometries.

    alpha_mean = float(train["alpha_deg"].mean())
    alpha_std = float(train["alpha_deg"].std() + 1e-8)
    Xtr, Xv, Xte = (make_inputs(d, alpha_mean, alpha_std) for d in (train, val, test))
    Ytr_raw, Yv_raw, Yte_raw = (make_targets(d) for d in (train, val, test))
    y_mean = Ytr_raw.mean(axis=(0, 2, 3), keepdims=True)
    y_std = Ytr_raw.std(axis=(0, 2, 3), keepdims=True) + 1e-8
    Ytr, Yv, Yte = [(y - y_mean) / y_std for y in (Ytr_raw, Yv_raw, Yte_raw)]

    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                        batch_size=8, shuffle=True)
    Xv_t, Yv_t = torch.from_numpy(Xv), torch.from_numpy(Yv)
    model = UNet2D()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best, best_state, stale = float("inf"), None, 0
    history = {"train": [], "validation": []}
    for epoch in range(80):
        model.train(); batch_losses = []
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb), yb)
            loss.backward(); opt.step()
            batch_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_loss = float(F.mse_loss(model(Xv_t), Yv_t))
        history["train"].append(float(np.mean(batch_losses)))
        history["validation"].append(val_loss)
        if val_loss < best - 1e-5:
            best, stale = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(Xte)).numpy()
    pred = pred_norm * y_std + y_mean

    metrics = {"dataset": "PINNeAPPle airfoil_rans_cst_re4e6_fields v1.0.0.post1",
               "grid_shape": [H, W], "input_channels": ["x/200", "y/200", "standardized alpha_deg"],
               "target_channels": list(FIELDS), "status_filter": "converged",
               "n_train": int(len(train["alpha_deg"])), "n_validation": int(len(val["alpha_deg"])),
               "n_test": int(len(test["alpha_deg"])), "train_shapes": sorted(map(str, np.unique(train["shape_id"]))),
               "validation_shapes": sorted(map(str, val_shapes)),
               "test_shapes": sorted(map(str, np.unique(test["shape_id"]))),
               "best_epoch": int(np.argmin(history["validation"]) + 1), "seed": SEED,
               "model": "2D U-Net, 3 input channels, 3 output channels, widths 8/16/32/64",
               "metrics": {}}
    for ci, field in enumerate(FIELDS):
        truth_c = Yte_raw[:, ci].ravel()
        pred_c = pred[:, ci].ravel()
        metrics["metrics"][field] = {
            "mae": float(mean_absolute_error(truth_c, pred_c)),
            "rmse": float(mean_squared_error(truth_c, pred_c) ** 0.5),
            "r2": float(r2_score(truth_c, pred_c)),
        }
    torch.save({"state_dict": model.state_dict(), "y_mean": y_mean.ravel().tolist(),
                "y_std": y_std.ravel().tolist(), "alpha_mean": alpha_mean,
                "alpha_std": alpha_std, "grid_shape": [H, W], "fields": FIELDS},
               OUT / "unet2d_fields.pt")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plt.figure(figsize=(6, 4)); plt.plot(history["train"], label="Train")
    plt.plot(history["validation"], label="Validation"); plt.xlabel("Epoca")
    plt.ylabel("MSE standardizzato"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "loss.png", dpi=180); plt.close()

    # A held-out geometry: true field, prediction, and signed error.
    sample_i = 0
    np.savez_compressed(OUT / "example_test_prediction.npz", truth=Yte_raw[sample_i],
                        prediction=pred[sample_i], x=test["x"][sample_i].reshape(H, W),
                        y=test["y"][sample_i].reshape(H, W),
                        shape_id=str(test["shape_id"][sample_i]),
                        alpha_deg=float(test["alpha_deg"][sample_i]))
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    for ri, field in enumerate(FIELDS):
        vtrue, vpred = Yte_raw[sample_i, ri], pred[sample_i, ri]
        lim = max(float(np.percentile(np.abs(vtrue), 99)), float(np.percentile(np.abs(vpred), 99)))
        im = axes[ri, 0].imshow(vtrue, origin="lower", cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
        axes[ri, 0].set_title(f"{field} reale"); fig.colorbar(im, ax=axes[ri, 0], fraction=.046)
        im = axes[ri, 1].imshow(vpred, origin="lower", cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
        axes[ri, 1].set_title(f"{field} U-Net"); fig.colorbar(im, ax=axes[ri, 1], fraction=.046)
        diff = vpred - vtrue
        dlim = max(float(np.percentile(np.abs(diff), 99)), 1e-8)
        im = axes[ri, 2].imshow(diff, origin="lower", cmap="coolwarm", vmin=-dlim, vmax=dlim, aspect="auto")
        axes[ri, 2].set_title("Errore predetto − reale"); fig.colorbar(im, ax=axes[ri, 2], fraction=.046)
    fig.suptitle(f"Geometria test {test['shape_id'][sample_i]}, α={test['alpha_deg'][sample_i]:.1f}°")
    fig.savefig(OUT / "example_fields.png", dpi=160); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
