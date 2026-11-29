"""Domain-adapt `Jiyog/roberta-base-debagreement` strictly on RumourEval-2019 Train+Dev.

Zero-leakage transfer learning:
  - Preserves the pretrained 3-class DEBAGREEMENT classification head
    (`{0: "oppose", 1: "neutral", 2: "support"}` as verified by the calibration probe).
  - Trains strictly on `RumourEval-2019` `train` (4,878 pairs) and validates on `dev`
    (1,440 pairs), never touching held-out `test` (1,675 pairs).
  - Uses mild sqrt inverse class weighting to handle RumourEval's ~88%-neutral prior
    without triggering false-positive explosions on comments/queries.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_rumoureval_sdqc import download_and_extract_rumoureval, load_rumoureval_sdqc_pairs
from src.nlp.dual_edge_scorer import (
    DEBAGREEMENT_STANCE_MODEL_NAME,
    _cuda_autocast,
    _effective_max_length,
    _make_grad_scaler,
    _should_use_fp16_amp,
    load_tokenizer_safe,
    normalize_social_text,
)
from src.utils.seed import seed_everything

# Canonical DEBAGREEMENT head order verified by calibration probe on Jiyog/roberta-base-debagreement
DEBAGREE_ID2LABEL: dict[int, str] = {0: "oppose", 1: "neutral", 2: "support"}
DEBAGREE_LABEL2ID: dict[str, int] = {"oppose": 0, "neutral": 1, "support": 2}


def _map_sdqc_to_debagreement_idx(sdqc_label: str) -> int:
    low = str(sdqc_label or "").strip().lower()
    if low in {"deny", "denying", "oppose", "disagree"}:
        return 0
    if low in {"support", "supporting", "agree"}:
        return 2
    return 1


def _compute_sqrt_class_weights(labels: Sequence[int], num_classes: int = 3) -> list[float]:
    arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    total = float(max(1, arr.size))
    raw = np.sqrt(total / (float(num_classes) * np.maximum(counts, 1.0)))
    raw = np.where(counts > 0, raw, 1.0)
    mean_w = float(np.mean(raw))
    if mean_w > 0.0:
        raw = raw / mean_w
    return [float(x) for x in raw.tolist()]


class _EnPairDataset(Dataset):
    def __init__(self, rows: Sequence[Mapping[str, Any]], *, context_mode: str = "parent") -> None:
        self.items: list[tuple[str, str, int]] = []
        for r in rows:
            u_raw = (
                r.get("root_text")
                if context_mode == "root" and r.get("root_text")
                else r.get("parent_text")
            )
            u = normalize_social_text(u_raw or "", lang="en")
            v = normalize_social_text(r.get("reply_text") or "", lang="en")
            if not u or not v:
                continue
            y = _map_sdqc_to_debagreement_idx(str(r.get("sdqc_label") or ""))
            self.items.append((u, v, y))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[str, str, int]:
        return self.items[idx]


def finetune_en_rumoureval_teacher(
    *,
    data_dir: Path = Path("data/raw/rumoureval2019"),
    output_dir: Path = Path("checkpoints/en_stance_debagreement_rumoureval"),
    base_model: str = DEBAGREEMENT_STANCE_MODEL_NAME,
    context_mode: str = "parent",
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_length: int = 256,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fine-tune DEBAGREEMENT stance teacher on RumourEval-2019 Train+Dev strictly."""
    seed_everything(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = _should_use_fp16_amp(target_device)

    extracted = download_and_extract_rumoureval(data_dir, split="train")
    train_pairs = load_rumoureval_sdqc_pairs(extracted, split="train")
    dev_pairs = load_rumoureval_sdqc_pairs(extracted, split="dev")

    train_ds = _EnPairDataset(train_pairs, context_mode=context_mode)
    dev_ds = _EnPairDataset(dev_pairs, context_mode=context_mode)
    if len(train_ds) == 0 or len(dev_ds) == 0:
        raise ValueError("Empty RumourEval train or dev split")

    train_labels = [y for _, _, y in train_ds.items]
    weights = _compute_sqrt_class_weights(train_labels, num_classes=3)
    class_weights_t = torch.tensor(weights, dtype=torch.float32, device=target_device)

    tok = load_tokenizer_safe(base_model)
    clf = AutoModelForSequenceClassification.from_pretrained(base_model).to(target_device)
    clf.config.id2label = dict(DEBAGREE_ID2LABEL)
    clf.config.label2id = dict(DEBAGREE_LABEL2ID)
    eff_max_len = _effective_max_length(max_length, encoder=clf, tokenizer=tok)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size * 2, shuffle=False)

    optimizer = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=0.01)
    scaler = _make_grad_scaler(enabled=use_amp)
    total_steps = max(1, max(1, epochs) * max(1, len(train_loader)))
    warmup_steps = max(1, int(round(0.10 * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (float(step + 1) / float(warmup_steps))
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score: tuple[float, float] = (-1.0, -1.0)
    history: list[dict[str, float]] = []
    best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}

    for epoch in range(1, max(1, int(epochs)) + 1):
        clf.train()
        total_loss = 0.0
        for u_b, v_b, y_b in train_loader:
            enc = tok(list(u_b), list(v_b), padding=True, truncation=True, max_length=eff_max_len, return_tensors="pt")
            enc = {k: v.to(target_device) for k, v in enc.items()}
            y_t = torch.as_tensor(y_b, dtype=torch.long, device=target_device)
            optimizer.zero_grad(set_to_none=True)
            with _cuda_autocast(enabled=use_amp):
                logits = clf(**enc).logits
            loss = F.cross_entropy(logits.float(), y_t, weight=class_weights_t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
            scale_before = scaler.get_scale() if use_amp else 1.0
            scaler.step(optimizer)
            scaler.update()
            if not use_amp or scaler.get_scale() >= scale_before:
                scheduler.step()
            total_loss += float(loss.item()) * len(y_b)

        clf.eval()
        preds, trues = [], []
        with torch.no_grad():
            for u_b, v_b, y_b in dev_loader:
                enc = tok(list(u_b), list(v_b), padding=True, truncation=True, max_length=eff_max_len, return_tensors="pt")
                enc = {k: v.to(target_device) for k, v in enc.items()}
                with _cuda_autocast(enabled=use_amp):
                    logits = clf(**enc).logits
                preds.extend(logits.float().argmax(dim=-1).cpu().tolist())
                trues.extend(torch.as_tensor(y_b).tolist())

        kappa = float(cohen_kappa_score(trues, preds, labels=[0, 1, 2]))
        if math.isnan(kappa):
            kappa = 0.0
        macro_f1 = float(f1_score(trues, preds, labels=[0, 1, 2], average="macro", zero_division=0))
        epoch_stat = {
            "epoch": epoch,
            "train_loss": total_loss / float(len(train_ds)),
            "dev_kappa": kappa,
            "dev_macro_f1": macro_f1,
        }
        history.append(epoch_stat)
        if (kappa, macro_f1) >= best_score:
            best_score = (kappa, macro_f1)
            best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}

    clf.load_state_dict(best_state)
    clf.save_pretrained(out_path)
    if hasattr(tok, "save_pretrained"):
        tok.save_pretrained(out_path)

    metrics = {
        "base_model": base_model,
        "context_mode": context_mode,
        "num_train_pairs": len(train_ds),
        "num_dev_pairs": len(dev_ds),
        "sqrt_class_weights": weights,
        "best_dev_kappa": best_score[0],
        "best_dev_macro_f1": best_score[1],
        "history": history,
    }
    (out_path / "rumoureval_adapt_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Domain-adapt DEBAGREEMENT teacher on RumourEval-2019 Train+Dev.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/rumoureval2019"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/en_stance_debagreement_rumoureval"))
    parser.add_argument("--base-model", type=str, default=DEBAGREEMENT_STANCE_MODEL_NAME)
    parser.add_argument("--context-mode", choices=("parent", "root"), default="parent")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = finetune_en_rumoureval_teacher(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        base_model=args.base_model,
        context_mode=args.context_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
