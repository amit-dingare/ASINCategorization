"""Step 5a: end-to-end fine-tuned cross-encoder on `product_title [SEP] product_desc` (single-model alternative to D)."""
from __future__ import annotations

import copy
import math
import os

import numpy as np

os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")  # keep training offline (see tagger.py)


class CrossEncoderClassifier:
    """DistilBERT sequence classifier; the best epoch is chosen by VAL accuracy."""

    def __init__(self, cfg: dict, n_classes: int, seed: int, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from config import get_device
        self.cfg, self.seed, self.device = cfg, seed, device or get_device()
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(cfg["model_name"])
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=n_classes).to(self.device)

    def _batches(self, titles: list[str], descs: list[str], order: list[int]):
        bs = self.cfg["batch_size"]
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = self.tok([titles[j] for j in idx], [descs[j] for j in idx], truncation="only_second",
                           max_length=self.cfg["max_length"], padding=True, return_tensors="pt")
            yield idx, {k: v.to(self.device) for k, v in enc.items()}

    def fit(self, titles, descs, y, val_titles, val_descs, val_y) -> dict:
        import torch
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["lr"], weight_decay=0.01)
        steps = self.cfg["epochs"] * math.ceil(len(titles) / self.cfg["batch_size"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.cfg["lr"], total_steps=steps, pct_start=0.1)
        g = torch.Generator().manual_seed(self.seed)
        yt = torch.tensor(np.asarray(y), device=self.device)
        best, best_acc, hist = None, -1.0, []
        for ep in range(self.cfg["epochs"]):
            self.model.train()
            order = torch.randperm(len(titles), generator=g).tolist()
            for idx, enc in self._batches(titles, descs, order):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    logits = self.model(**enc).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), yt[idx], label_smoothing=0.05)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step()
            acc = float((self.predict_proba(val_titles, val_descs).argmax(1) == np.asarray(val_y)).mean())
            hist.append({"epoch": ep + 1, "val_acc": round(acc, 4)})
            print(f"  cross-encoder seed {self.seed} epoch {ep + 1}: val acc {acc:.3f}", flush=True)
            if acc > best_acc:
                best_acc, best = acc, copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best)
        self.model.eval()
        return {"history": hist, "best_val_acc": best_acc}

    def predict_proba(self, titles: list[str], descs: list[str]) -> np.ndarray:
        import torch
        self.model.eval()
        out = np.zeros((len(titles), self.model.config.num_labels), dtype=np.float32)
        with torch.no_grad():
            for idx, enc in self._batches(list(titles), list(descs), list(range(len(titles)))):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    logits = self.model(**enc).logits
                out[idx] = torch.softmax(logits.float(), -1).cpu().numpy()
        return out
