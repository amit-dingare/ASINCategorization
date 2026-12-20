"""Category classifier: a small MLP trained identically for every setup (Step 4)."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from config import get_device


class MLP(nn.Module):
    def __init__(self, d_in: int, n_classes: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden // 2, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, n_classes: int,
              cfg: dict, seed: int, device: str | None = None) -> tuple[MLP, dict]:
    """AdamW + early stopping on val loss; returns the best-epoch model and its history."""
    device = device or get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(X_tr.shape[1], n_classes, cfg["hidden"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    Xt, yt = torch.tensor(X_tr, dtype=torch.float32, device=device), torch.tensor(y_tr, device=device)
    Xv, yv = torch.tensor(X_va, dtype=torch.float32, device=device), torch.tensor(y_va, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_loss, bad, hist = None, float("inf"), 0, []
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xt), generator=g).to(device)
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            loss = nn.functional.cross_entropy(model(Xt[idx]), yt[idx], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lv = nn.functional.cross_entropy(model(Xv), yv).item()
            av = (model(Xv).argmax(1) == yv).float().mean().item()
        hist.append({"epoch": ep + 1, "val_loss": round(lv, 4), "val_acc": round(av, 4)})
        if lv < best_loss - 1e-4:
            best_loss, best, bad = lv, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best)
    model.eval()
    return model, {"history": hist, "best_val_loss": round(best_loss, 4),
                   "best_epoch": int(np.argmin([h["val_loss"] for h in hist]) + 1)}


def predict_proba(model: MLP, X: np.ndarray, device: str | None = None) -> np.ndarray:
    device = device or next(model.parameters()).device.type
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X, dtype=torch.float32, device=device)), 1).cpu().numpy()


def save_classifier(path, model: MLP, meta: dict) -> None:
    """Save MLP weights with everything needed to rebuild and use it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_classifier(path, device: str | None = None) -> tuple[MLP, dict]:
    device = device or get_device()
    ck = torch.load(path, map_location=device, weights_only=False)
    model = MLP(ck["d_in"], len(ck["classes"]), ck["hidden"], ck["dropout"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, {k: v for k, v in ck.items() if k != "state_dict"}
