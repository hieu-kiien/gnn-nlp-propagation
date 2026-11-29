"""Cloud-GPU Single-Token QLoRA & Large NLI Encoder Stance Training, Evaluation, and Sharded Scoring.

Supports two zero-leakage backends under one unified CLI & Python API:
  1. `qwen_qlora` (e.g., `Qwen/Qwen2.5-7B-Instruct` in 4-bit NF4 QLoRA + Single-Token `[A, B, C]` head):
     single forward pass (zero `.generate()`), ~150-250 edges/sec on 2x T4.
  2. `encoder` (e.g., `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` with NLI remap):
     safe FP32 on T4 (BF16 when supported) to prevent DeBERTa attention overflow.

CLI modes:
  --train        Train strictly on Train splits (optional RumourEval Train+Dev for EN), calibrate
                 `neutral_logit_bias` on inner Val / Dev, save checkpoint + `stance_v2_meta.json`.
  --eval-vn      Evaluate on held-out VN 120 pairs (+ 20 pilot / 140 apples-to-apples) + 30 Test trees + PPI.
  --eval-en      Evaluate on RumourEval-2019 (`--eval-split dev|test`).
  --score-corpus Score deterministic shard (`--shard-rank R --num-shards N`) with resume checkpointing.
  --merge-shards Merge all shards into `--dst-dir/nlp_features.pt`, preserving verified `h_uv` and
                 recomputing BFS root-aligned `node_root_stance` + schema validation.
"""

from __future__ import annotations

import argparse
import csv
import gc
import glob
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_vn_v2_features import _compute_bfs_root_stance
from scripts.compute_kappa import evaluate_rumoureval_sdqc
from scripts.eval_rumoureval_sdqc import download_and_extract_rumoureval, load_rumoureval_sdqc_pairs
from scripts.eval_vn_teacher_pilot import evaluate_vn_teacher_pilot
from src.data.pyg_dataset import load_topic_splits_json
from src.data.schema import load_cascade_parquet
from src.nlp.dual_edge_scorer import (
    STANCE_LABELS,
    _cuda_autocast,
    _make_grad_scaler,
    _stance_conf_to_probs,
    load_tokenizer_safe,
    normalize_social_text,
)
from src.nlp.extract_features import validate_feature_tensors
from src.utils.seed import seed_everything

QWEN25_7B_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DEBERTA_V3_LARGE_MNLI_NAME = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
STANCE_TO_IDX: dict[str, int] = {"support": 0, "neutral": 1, "oppose": 2}
META_FILENAME = "stance_v2_meta.json"


def _resolve_backend_amp(backend: str, model_name: str, device: torch.device) -> tuple[bool, torch.dtype]:
    """Select numerically safe autocast precision (FP16 for Qwen on T4, FP32/BF16 for DeBERTa)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, torch.float32
    has_bf16 = hasattr(torch.cuda, "is_bf16_supported") and bool(torch.cuda.is_bf16_supported())
    if backend == "qwen_qlora":
        return True, (torch.bfloat16 if has_bf16 else torch.float16)
    low = str(model_name).lower()
    if "deberta" in low:
        return (True, torch.bfloat16) if has_bf16 else (False, torch.float32)
    return True, (torch.bfloat16 if has_bf16 else torch.float16)


def format_stance_prompt(root: str, parent: str, reply: str, lang: str = "vi") -> str:
    """Format compact single-token stance classification prompt ending with `(A/B/C):`."""
    r = normalize_social_text(root or "", lang=lang)[:180]
    p = normalize_social_text(parent or "", lang=lang)[:280]
    v = normalize_social_text(reply or "", lang=lang)[:280]
    if str(lang).lower().startswith("en"):
        return (
            "Classify the REPLY stance toward the PARENT post "
            "(A=Support/Agree, B=Neutral/Query/Comment, C=Oppose/Deny).\n"
            f"Root: {r}\n"
            f"Parent: {p}\n"
            f"Reply: {v}\n"
            "Answer (A/B/C):"
        )
    return (
        "Phân loại lập trường của BÌNH LUẬN đối với BÀI TRẢ LỜI TRỰC TIẾP "
        "(A=Tán thành/Đồng ý kể cả khi cùng chửi bên thứ 3, B=Trung lập/Hỏi/Không rõ, C=Phản đối/Bác bỏ).\n"
        f"Bài gốc: {r}\n"
        f"Bài trả lời trực tiếp: {p}\n"
        f"Bình luận: {v}\n"
        "Trả lời 1 chữ cái (A/B/C):"
    )


def resolve_abc_token_ids(tokenizer: Any) -> list[int]:
    """Resolve distinct single-token IDs for `[A=support, B=neutral, C=oppose]`."""
    for cand in (("A", "B", "C"), (" A", " B", " C")):
        ids: list[int] = []
        ok = True
        for token_str in cand:
            try:
                enc = tokenizer.encode(token_str, add_special_tokens=False)
            except TypeError:
                enc = tokenizer.encode(token_str)
            if len(enc) != 1:
                ok = False
                break
            ids.append(int(enc[0]))
        if ok and len(set(ids)) == 3:
            return ids

    # Fallback: take last token ID if single-token lookup failed but suffix tokens are distinct
    fallback: list[int] = []
    for token_str in ("A", "B", "C"):
        try:
            enc = tokenizer.encode(token_str, add_special_tokens=False)
        except TypeError:
            enc = tokenizer.encode(token_str)
        if not enc:
            raise ValueError(f"Tokenizer returned empty IDs for {token_str!r}")
        fallback.append(int(enc[-1]))
    if len(set(fallback)) != 3:
        raise ValueError(f"Could not resolve 3 distinct A/B/C token IDs: {fallback}")
    return fallback


def resolve_nli_label_remap(config: Any) -> list[int]:
    """Map pretrained NLI/stance `id2label` indices to `[support, neutral, oppose]`."""
    id2label = getattr(config, "id2label", None)
    if not isinstance(id2label, Mapping) or len(id2label) != 3:
        return [0, 1, 2]
    norm_to_idx: dict[int, str] = {}
    for k, v in id2label.items():
        try:
            norm_to_idx[int(k)] = str(v).strip().lower()
        except (TypeError, ValueError):
            continue
    if len(norm_to_idx) != 3:
        return [0, 1, 2]

    sup_idx = next((i for i, name in norm_to_idx.items() if "entail" in name or "support" in name or "agree" in name), None)
    neu_idx = next((i for i, name in norm_to_idx.items() if "neutral" in name), None)
    opp_idx = next((i for i, name in norm_to_idx.items() if "contradict" in name or "oppose" in name or "disagree" in name or "deny" in name), None)
    if sup_idx is not None and neu_idx is not None and opp_idx is not None and len({sup_idx, neu_idx, opp_idx}) == 3:
        return [sup_idx, neu_idx, opp_idx]
    return [0, 1, 2]


def _extract_single_token_logits(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    abc_token_ids: Sequence[int],
) -> torch.Tensor:
    """Run one CausalLM forward pass and slice final non-pad token logits over `[A, B, C]`."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits if hasattr(out, "logits") else out["logits"]
    last_pos = attention_mask.long().sum(dim=1).clamp(min=1) - 1
    batch_idx = torch.arange(logits.size(0), device=logits.device)
    token_logits = logits[batch_idx, last_pos]
    idx_t = torch.as_tensor(list(abc_token_ids), dtype=torch.long, device=logits.device)
    return token_logits.index_select(dim=-1, index=idx_t)


def verify_zero_leakage_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    splits_json: Path | None = None,
    forbidden_audit_csvs: Sequence[Path] = (),
) -> None:
    """Fail immediately if any training row touches Val/Test topics or held-out audit edges."""
    if splits_json is not None and Path(splits_json).is_file():
        sp = load_topic_splits_json(splits_json)
        forbidden_topics = {str(t) for t in sp.get("val", [])} | {str(t) for t in sp.get("test", [])}
        leaked_topics = [
            str(r.get("topic_id"))
            for r in rows
            if str(r.get("topic_id") or "").strip() in forbidden_topics
        ]
        if leaked_topics:
            raise ValueError(
                f"Data leakage detected: {len(leaked_topics)} rows belong to Val/Test topics (e.g. {leaked_topics[:3]})."
            )

    forbidden_eids: set[str] = set()
    for csv_p in forbidden_audit_csvs:
        p = Path(csv_p)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                eid = str(row.get("edge_id") or "").strip()
                if eid:
                    forbidden_eids.add(eid)
    if forbidden_eids:
        leaked_eids = [
            str(r.get("edge_id"))
            for r in rows
            if str(r.get("edge_id") or "").strip() in forbidden_eids
        ]
        if leaked_eids:
            raise ValueError(
                f"Audit leakage detected: {len(leaked_eids)} training rows overlap held-out audit CSVs (e.g. {leaked_eids[:3]})."
            )


def _normalize_row_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize heterogeneous VN JSON or RumourEval row dict into unified training format."""
    lbl_raw = str(raw.get("pred_label") or raw.get("stance") or "").strip().lower()
    if not lbl_raw and raw.get("sdqc_label") is not None:
        sdqc = str(raw["sdqc_label"]).strip().lower()
        if sdqc in {"support", "supporting", "agree"}:
            lbl_raw = "support"
        elif sdqc in {"deny", "denying", "oppose", "disagree"}:
            lbl_raw = "oppose"
        else:
            lbl_raw = "neutral"
    if lbl_raw not in STANCE_TO_IDX:
        lbl_raw = "neutral"

    probs = raw.get("stance_probs")
    if isinstance(probs, Sequence) and len(probs) == 3:
        p_vec = [float(probs[0]), float(probs[1]), float(probs[2])]
    else:
        conf = float(raw.get("confidence", 0.90))
        p_vec = list(_stance_conf_to_probs(lbl_raw, conf))

    return {
        "edge_id": str(raw.get("edge_id") or raw.get("id") or ""),
        "cascade_id": str(raw.get("cascade_id") or raw.get("thread_id") or raw.get("edge_id") or raw.get("id") or ""),
        "topic_id": str(raw.get("topic_id") or ""),
        "root_text": str(raw.get("root_text") or ""),
        "parent_text": str(raw.get("parent_text") or ""),
        "reply_text": str(raw.get("reply_text") or ""),
        "pred_label": lbl_raw,
        "stance_idx": STANCE_TO_IDX[lbl_raw],
        "stance_probs": p_vec,
    }


def _compute_sqrt_class_weights(indices: Sequence[int]) -> np.ndarray:
    arr = np.asarray(indices, dtype=np.int64)
    counts = np.bincount(arr, minlength=3).astype(np.float64)
    w = np.sqrt(float(max(1, arr.size)) / (3.0 * np.maximum(counts, 1.0)))
    w = np.where(counts > 0, w, 1.0)
    mean_w = float(np.mean(w))
    return (w / max(1e-6, mean_w)).astype(np.float32)


class _StancePairDataset(Dataset):
    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Mapping[str, Any]:
        return self.rows[idx]


def _prepare_tokenizer_for_qwen(tok: Any) -> None:
    tok.padding_side = "right"
    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token


def _encode_batch_for_backend(
    rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    backend: str,
    lang: str,
    max_length: int,
) -> dict[str, torch.Tensor]:
    if backend == "qwen_qlora":
        _prepare_tokenizer_for_qwen(tokenizer)
        prompts = [
            format_stance_prompt(
                str(r.get("root_text") or ""),
                str(r.get("parent_text") or ""),
                str(r.get("reply_text") or ""),
                lang=lang,
            )
            for r in rows
        ]
        enc = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )
        return {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}

    contexts = [
        "[ROOT] "
        + normalize_social_text(str(r.get("root_text") or ""), lang=lang)[:180]
        + " [PARENT] "
        + normalize_social_text(str(r.get("parent_text") or ""), lang=lang)[:280]
        for r in rows
    ]
    replies = [normalize_social_text(str(r.get("reply_text") or ""), lang=lang)[:280] for r in rows]
    enc = tokenizer(
        contexts,
        replies,
        padding=True,
        truncation=True,
        max_length=int(max_length),
        return_tensors="pt",
    )
    return {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}


def _build_training_model_and_tok(
    *,
    backend: str,
    model_name: str,
    device: torch.device,
    compute_dtype: torch.dtype,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
) -> tuple[Any, Any, list[int] | None, list[int]]:
    tok = load_tokenizer_safe(model_name)
    if backend == "qwen_qlora":
        _prepare_tokenizer_for_qwen(tok)
        abc_ids = resolve_abc_token_ids(tok)
        model_kwargs: dict[str, Any] = {}
        if device.type == "cuda" and torch.cuda.is_available():
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            model_kwargs["quantization_config"] = bnb_cfg
            model_kwargs["device_map"] = {"": int(device.index or 0)}
            model_kwargs["torch_dtype"] = compute_dtype
            base_model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            base_model.config.use_cache = False
            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
            lora_cfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg)
        else:
            from peft import LoraConfig, get_peft_model

            base_model = AutoModelForCausalLM.from_pretrained(model_name)
            base_model.config.use_cache = False
            lora_cfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg).to(device)
        for p in model.parameters():
            if p.requires_grad and p.data.dtype != torch.float32:
                p.data = p.data.float()
        return model, tok, abc_ids, [0, 1, 2]

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, ignore_mismatched_sizes=True
    ).to(device)
    remap = resolve_nli_label_remap(model.config)
    return model, tok, None, remap


def _calibrate_neutral_bias(val_logits: torch.Tensor, val_trues: Sequence[int]) -> tuple[float, tuple[float, float]]:
    if val_logits.numel() == 0:
        return 0.0, (0.0, 0.0)
    best_bias = 0.0
    best_score = (-2.0, -2.0)
    for step_idx in range(26):
        cand_bias = round(-1.5 + 0.1 * step_idx, 2)
        adj = val_logits.clone()
        adj[:, 1] = adj[:, 1] + cand_bias
        preds = adj.argmax(dim=-1).tolist()
        ck = float(cohen_kappa_score(val_trues, preds, labels=[0, 1, 2]))
        if math.isnan(ck):
            ck = 0.0
        cf1 = float(f1_score(val_trues, preds, labels=[0, 1, 2], average="macro", zero_division=0))
        if (ck, cf1) > best_score:
            best_score = (ck, cf1)
            best_bias = cand_bias
    return float(best_bias), best_score


def train_stance_v2_model(
    *,
    backend: str = "qwen_qlora",
    model_name: str | None = None,
    lang: str = "vi",
    train_json: Path | None = Path("data/interim/vn_v2_frontier_teacher_train_6k.json"),
    extra_train_json: Path | None = None,
    rumoureval_dir: Path = Path("data/raw/rumoureval2019"),
    splits_json: Path | None = None,
    forbidden_audit_csvs: Sequence[Path] = (
        Path("data/interim/human_audit_vi_120.csv"),
        Path("data/interim/pilot_calibration_vi_20.csv"),
    ),
    output_dir: Path = Path("checkpoints/qwen7b_vn_lora_6k"),
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 1.5e-4,
    warmup_ratio: float = 0.08,
    max_length: int = 320,
    temperature: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Single-Token QLoRA or Large Encoder stance model with strict zero-leakage checks."""
    seed_everything(seed)
    resolved_model = model_name or (
        QWEN25_7B_MODEL_NAME if backend == "qwen_qlora" else DEBERTA_V3_LARGE_MNLI_NAME
    )

    extra_rows: list[dict[str, Any]] = []
    if str(lang).lower().startswith("en"):
        extracted = download_and_extract_rumoureval(rumoureval_dir, split="train")
        re_train = [_normalize_row_record(r) for r in load_rumoureval_sdqc_pairs(extracted, split="train")]
        re_dev = [_normalize_row_record(r) for r in load_rumoureval_sdqc_pairs(extracted, split="dev")]
        if extra_train_json is not None and Path(extra_train_json).is_file():
            raw_extra = json.loads(Path(extra_train_json).read_text(encoding="utf-8"))
            extra_rows = [_normalize_row_record(r) for r in raw_extra]
            verify_zero_leakage_rows(
                extra_rows,
                splits_json=splits_json or Path("data/processed/pheme/topic_splits.json"),
                forbidden_audit_csvs=(),
            )
        inner_train = re_train + extra_rows
        inner_val = re_dev
    else:
        if train_json is None or not Path(train_json).is_file():
            raise FileNotFoundError(f"Training JSON not found: {train_json}")
        raw_rows = json.loads(Path(train_json).read_text(encoding="utf-8"))
        all_rows = [_normalize_row_record(r) for r in raw_rows]
        if len(all_rows) < 20:
            raise ValueError(f"Expected >= 20 training rows, got {len(all_rows)}")
        verify_zero_leakage_rows(
            all_rows,
            splits_json=splits_json or Path("data/processed/vn/topic_splits.json"),
            forbidden_audit_csvs=forbidden_audit_csvs,
        )
        cids = sorted({r["cascade_id"] for r in all_rows})
        rng = random.Random(seed)
        rng.shuffle(cids)
        n_val = max(1, int(round(0.10 * len(cids))))
        val_cids = set(cids[:n_val])
        inner_train = [r for r in all_rows if r["cascade_id"] not in val_cids]
        inner_val = [r for r in all_rows if r["cascade_id"] in val_cids]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = _resolve_backend_amp(backend, resolved_model, device)
    model, tok, abc_ids, label_remap = _build_training_model_and_tok(
        backend=backend,
        model_name=resolved_model,
        device=device,
        compute_dtype=amp_dtype if use_amp else torch.float16,
    )

    def _collate(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        enc = _encode_batch_for_backend(
            batch, tokenizer=tok, backend=backend, lang=lang, max_length=max_length
        )
        t_probs = torch.tensor([b["stance_probs"] for b in batch], dtype=torch.float32)
        t_lbl = torch.tensor([int(b["stance_idx"]) for b in batch], dtype=torch.long)
        return {**enc, "t_probs": t_probs, "t_lbl": t_lbl}

    train_loader = DataLoader(_StancePairDataset(inner_train), batch_size=max(1, int(batch_size)), shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(_StancePairDataset(inner_val), batch_size=max(1, int(batch_size) * 2), shuffle=False, collate_fn=_collate)

    w_ce = _compute_sqrt_class_weights([int(r["stance_idx"]) for r in inner_train])
    w_ce_t = torch.tensor(w_ce, dtype=torch.float32, device=device)

    accum = max(1, int(grad_accum_steps))
    n_epochs = max(1, int(epochs))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    total_steps = max(1, steps_per_epoch * n_epochs)
    warmup_steps = max(1, int(round(total_steps * float(warmup_ratio))))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = _make_grad_scaler(enabled=use_scaler)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_score: tuple[float, float] = (-2.0, -2.0)
    best_val_logits = torch.empty((0, 3), dtype=torch.float32)
    best_val_trues: list[int] = []
    history: list[dict[str, float]] = []

    remap_t = torch.tensor(label_remap, dtype=torch.long, device=device)
    t_start = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        seen_samples = 0
        opt_step = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader, start=1):
            inp = {k: v.to(device) for k, v in batch.items() if k in {"input_ids", "attention_mask", "token_type_ids"}}
            t_probs = batch["t_probs"].to(device).clamp(1e-6, 1.0)
            t_lbl = batch["t_lbl"].to(device)

            with _cuda_autocast(enabled=use_amp, dtype=amp_dtype):
                if backend == "qwen_qlora":
                    assert abc_ids is not None
                    s_logits = _extract_single_token_logits(model, inp["input_ids"], inp["attention_mask"], abc_ids).float()
                else:
                    s_logits = model(**inp).logits.float().index_select(dim=-1, index=remap_t)
                loss_kl = F.kl_div(
                    F.log_softmax(s_logits / float(temperature), dim=-1),
                    F.softmax(torch.log(t_probs) / float(temperature), dim=-1),
                    reduction="batchmean",
                ) * (float(temperature) ** 2)
                loss_ce = F.cross_entropy(s_logits, t_lbl, weight=w_ce_t)
                loss = 0.35 * loss_kl + 0.65 * loss_ce

            scaler.scale(loss / float(accum)).backward()
            total_loss += float(loss.item()) * len(t_lbl)
            seen_samples += len(t_lbl)
            if batch_idx % accum == 0 or batch_idx == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scale_before = scaler.get_scale() if use_scaler else 1.0
                scaler.step(optimizer)
                scaler.update()
                if not use_scaler or scaler.get_scale() >= scale_before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 50 == 0 or batch_idx == n_batches:
                    print(
                        f"  [epoch {epoch}/{n_epochs} step {opt_step}/{steps_per_epoch}] "
                        f"avg_loss={total_loss / float(max(1, seen_samples)):.4f} "
                        f"elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )

        model.eval()
        val_logits_list: list[torch.Tensor] = []
        val_trues: list[int] = []
        val_preds: list[int] = []
        with torch.inference_mode():
            for batch in val_loader:
                inp = {k: v.to(device) for k, v in batch.items() if k in {"input_ids", "attention_mask", "token_type_ids"}}
                with _cuda_autocast(enabled=use_amp, dtype=amp_dtype):
                    if backend == "qwen_qlora":
                        assert abc_ids is not None
                        logits = _extract_single_token_logits(model, inp["input_ids"], inp["attention_mask"], abc_ids).float()
                    else:
                        logits = model(**inp).logits.float().index_select(dim=-1, index=remap_t)
                val_logits_list.append(logits.cpu())
                val_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                val_trues.extend(batch["t_lbl"].tolist())

        val_logits_cat = torch.cat(val_logits_list, dim=0) if val_logits_list else torch.empty((0, 3))
        vk = float(cohen_kappa_score(val_trues, val_preds, labels=[0, 1, 2])) if val_trues else 0.0
        if math.isnan(vk):
            vk = 0.0
        vf1 = float(f1_score(val_trues, val_preds, labels=[0, 1, 2], average="macro", zero_division=0)) if val_trues else 0.0
        stat = {"epoch": float(epoch), "train_loss": total_loss / float(max(1, len(inner_train))), "val_kappa": vk, "val_macro_f1": vf1}
        history.append(stat)
        print(f"  [epoch {epoch}/{n_epochs}] train_loss={stat['train_loss']:.4f} val_kappa={vk:.4f} val_macro_f1={vf1:.4f}", flush=True)

        if (vk, vf1) >= best_score:
            best_score = (vk, vf1)
            best_val_logits = val_logits_cat
            best_val_trues = val_trues
            model.save_pretrained(out_path)
            if hasattr(tok, "save_pretrained"):
                tok.save_pretrained(out_path)

    best_bias, best_cal = _calibrate_neutral_bias(best_val_logits, best_val_trues)
    meta = {
        "backend": backend,
        "base_model": resolved_model,
        "lang": lang,
        "max_length": int(max_length),
        "neutral_logit_bias": float(best_bias),
        "abc_token_ids": abc_ids,
        "label_remap": label_remap,
        "num_inner_train": len(inner_train),
        "num_inner_val": len(inner_val),
        "best_val_kappa": float(best_score[0]),
        "best_val_macro_f1": float(best_score[1]),
        "calibrated_val_kappa": float(best_cal[0]),
        "calibrated_val_macro_f1": float(best_cal[1]),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "history": history,
    }
    (out_path / META_FILENAME).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


class StanceV2Adapter:
    """Unified `.score_pairs(...)` wrapper loading saved `qwen_qlora` or `encoder` checkpoint."""

    def __init__(
        self,
        ckpt_dir: Path,
        *,
        device: torch.device | None = None,
        batch_size: int = 32,
        max_length: int | None = None,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        meta_path = self.ckpt_dir / META_FILENAME
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        self.backend = str(self.meta.get("backend") or "qwen_qlora")
        self.base_model = str(self.meta.get("base_model") or "")
        self.lang = str(self.meta.get("lang") or "vi")
        self.max_length = int(max_length or self.meta.get("max_length") or 256)
        self.default_batch_size = int(batch_size)
        self.neutral_logit_bias = float(self.meta.get("neutral_logit_bias") or 0.0)
        self.include_root = True
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp, self.amp_dtype = _resolve_backend_amp(self.backend, self.base_model, self.device)

        self.tok = load_tokenizer_safe(self.ckpt_dir)
        if self.backend == "qwen_qlora":
            _prepare_tokenizer_for_qwen(self.tok)
            self.abc_ids = list(self.meta.get("abc_token_ids") or resolve_abc_token_ids(self.tok))
            from peft import PeftConfig, PeftModel

            peft_cfg = PeftConfig.from_pretrained(self.ckpt_dir)
            base_name = self.base_model or str(peft_cfg.base_model_name_or_path)
            if self.device.type == "cuda" and torch.cuda.is_available():
                from transformers import BitsAndBytesConfig

                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.amp_dtype,
                )
                base = AutoModelForCausalLM.from_pretrained(
                    base_name,
                    quantization_config=bnb_cfg,
                    device_map={"": int(self.device.index or 0)},
                    torch_dtype=self.amp_dtype,
                )
                self.model = PeftModel.from_pretrained(base, self.ckpt_dir)
            else:
                base = AutoModelForCausalLM.from_pretrained(base_name)
                self.model = PeftModel.from_pretrained(base, self.ckpt_dir).to(self.device)
            self.label_remap = [0, 1, 2]
        else:
            self.abc_ids = None
            self.model = AutoModelForSequenceClassification.from_pretrained(self.ckpt_dir).to(self.device)
            self.label_remap = list(self.meta.get("label_remap") or resolve_nli_label_remap(self.model.config))
        self.model.eval()
        self._remap_t = torch.tensor(self.label_remap, dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def score_pairs(
        self,
        parent_texts: Sequence[str],
        reply_texts: Sequence[str],
        *,
        root_texts: Sequence[str] | None = None,
        batch_size: int | None = None,
        lang: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        n = len(reply_texts)
        if n == 0:
            return {
                "s_uv": np.zeros((0,), dtype=np.float32),
                "stance_probs": np.zeros((0, 3), dtype=np.float32),
                "pred_label": [],
            }
        bs = max(1, int(batch_size or self.default_batch_size))
        eff_lang = str(lang or self.lang)
        items = [
            (
                i,
                str(root_texts[i]) if root_texts is not None else "",
                str(parent_texts[i]),
                str(reply_texts[i]),
                len(str(parent_texts[i])) + len(str(reply_texts[i])),
            )
            for i in range(n)
        ]
        # Length-sort for minimal padding overhead during batch forward
        items.sort(key=lambda x: x[4])
        s_out = np.zeros((n,), dtype=np.float32)
        p_out = np.zeros((n, 3), dtype=np.float32)
        lbl_out = ["neutral"] * n

        for start in range(0, n, bs):
            chunk = items[start : start + bs]
            rows = [{"root_text": it[1], "parent_text": it[2], "reply_text": it[3]} for it in chunk]
            enc = _encode_batch_for_backend(
                rows, tokenizer=self.tok, backend=self.backend, lang=eff_lang, max_length=self.max_length
            )
            inp = {k: v.to(self.device) for k, v in enc.items()}
            with _cuda_autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                if self.backend == "qwen_qlora":
                    assert self.abc_ids is not None
                    logits = _extract_single_token_logits(self.model, inp["input_ids"], inp["attention_mask"], self.abc_ids).float()
                else:
                    logits = self.model(**inp).logits.float().index_select(dim=-1, index=self._remap_t)
            if abs(self.neutral_logit_bias) > 1e-9:
                logits = logits.clone()
                logits[:, 1] = logits[:, 1] + self.neutral_logit_bias
            probs = torch.softmax(logits, dim=-1)
            s_vec = (probs[:, 0] - probs[:, 2]).clamp(-1.0, 1.0).cpu().numpy()
            p_mat = probs.cpu().numpy()
            pids = probs.argmax(dim=-1).cpu().tolist()
            for j, it in enumerate(chunk):
                orig_idx = it[0]
                s_out[orig_idx] = float(s_vec[j])
                p_out[orig_idx] = p_mat[j]
                lbl_out[orig_idx] = STANCE_LABELS[int(pids[j])]
        return {"s_uv": s_out, "stance_probs": p_out, "pred_label": lbl_out}


def evaluate_vn_stance_v2(
    *,
    ckpt_dir: Path,
    output_json: Path = Path("results/results_gate2_vn_qwen7b_qlora_6k.json"),
    batch_size: int = 32,
    max_length: int | None = None,
) -> dict[str, Any]:
    """Evaluate Cloud Stance V2 model zero-leakage on 120 held-out VN pairs (+140 & 30 Test trees)."""
    t0 = time.perf_counter()
    adapter = StanceV2Adapter(ckpt_dir, batch_size=batch_size, max_length=max_length)
    res_120 = evaluate_vn_teacher_pilot(
        scorer=adapter,
        backend="qwen3",
        model_name=str(ckpt_dir),
        pair_csvs=(Path("data/interim/human_audit_vi_120.csv"),),
        batch_size=batch_size,
        eval_trees=True,
        output_json=None,
    )
    res_140 = evaluate_vn_teacher_pilot(
        scorer=adapter,
        backend="qwen3",
        model_name=str(ckpt_dir),
        batch_size=batch_size,
        eval_trees=False,
        output_json=None,
    )
    total_sec = max(1e-3, time.perf_counter() - t0)
    kappa = float(res_120["pair_metrics_140"]["cohen_kappa_unweighted"])
    tree_r = float((res_120.get("tree_metrics_30") or {}).get("pearson_r", 0.0))
    total_scored = 120 + int((res_120.get("tree_metrics_30") or {}).get("total_edges_scored", 0))
    payload = {
        "meta": adapter.meta,
        "heldout_test_120_pairs": res_120["pair_metrics_140"],
        "heldout_test_30_trees_all_1895_edges": res_120["tree_metrics_30"],
        "ppi_calibration_test": res_120["ppi_calibration"],
        "all_140_pairs_apples_to_apples": res_140["pair_metrics_140"],
        "edges_per_sec": round(float(total_scored) / total_sec, 2),
        "go_no_go_pass": bool(kappa >= 0.40 and tree_r >= 0.25),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    del adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def evaluate_en_stance_v2(
    *,
    ckpt_dir: Path,
    rumoureval_dir: Path = Path("data/raw/rumoureval2019"),
    split: str = "test",
    output_json: Path = Path("results/results_gate2_en_v2_rumoureval.json"),
    batch_size: int = 32,
    max_length: int | None = None,
) -> dict[str, Any]:
    """Evaluate EN Stance V2 model on RumourEval-2019 dev or held-out test split."""
    extracted = download_and_extract_rumoureval(rumoureval_dir, split=split)
    pairs = load_rumoureval_sdqc_pairs(extracted, split=split)
    t0 = time.perf_counter()
    adapter = StanceV2Adapter(ckpt_dir, batch_size=batch_size, max_length=max_length)
    scored = adapter.score_pairs(
        [str(p.get("parent_text") or "") for p in pairs],
        [str(p.get("reply_text") or "") for p in pairs],
        root_texts=[str(p.get("root_text") or "") for p in pairs],
        batch_size=batch_size,
        lang="en",
    )
    elapsed = max(1e-3, time.perf_counter() - t0)
    pred_map = {str(p.get("edge_id") or p.get("id")): scored["pred_label"][i] for i, p in enumerate(pairs)}
    tmp_path = output_json.parent / f".tmp_re_{split}.json"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_rows = [
        {
            "id": str(p.get("id") or p.get("edge_id") or i),
            "edge_id": str(p.get("edge_id") or p.get("id") or i),
            "sdqc_label": str(p["sdqc_label"]),
            "s_uv": float(scored["s_uv"][i]),
            "pred_label": str(scored["pred_label"][i]),
        }
        for i, p in enumerate(pairs)
    ]
    tmp_path.write_text(json.dumps(tmp_rows, ensure_ascii=False), encoding="utf-8")
    try:
        metrics = evaluate_rumoureval_sdqc(tmp_path, machine_predictions=pred_map)
    finally:
        tmp_path.unlink(missing_ok=True)

    payload = {
        "meta": {"ckpt_dir": str(ckpt_dir), "split": split, **adapter.meta},
        "rumoureval_sdqc": metrics,
        "edges_per_sec": round(float(len(pairs)) / elapsed, 2),
        "go_no_go_pass": bool(float(metrics["cohen_kappa_unweighted"]) >= 0.40),
    }
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    del adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def score_corpus_shard(
    *,
    src_dir: Path,
    ckpt_dir: Path,
    shard_out: Path,
    shard_rank: int = 0,
    num_shards: int = 1,
    batch_size: int = 32,
    max_length: int = 256,
    resume: bool = True,
) -> dict[str, Any]:
    """Deterministically score `idx % num_shards == shard_rank` edges with 5k-edge resume checkpoints."""
    t0 = time.perf_counter()
    nodes_tbl, edges_tbl = load_cascade_parquet(src_dir, validate=True)
    base_feats = torch.load(Path(src_dir) / "nlp_features.pt", map_location="cpu", weights_only=False)
    node_rows = nodes_tbl.to_pylist()
    edge_rows = edges_tbl.to_pylist()
    lang = str(base_feats.get("lang") or "vi")

    text_by_nid = {str(r["node_id"]): str(r.get("text") or "") for r in node_rows}
    root_by_cid: dict[str, str] = {}
    for r in node_rows:
        cid = str(r["cascade_id"])
        if bool(r.get("is_root")) or cid not in root_by_cid:
            root_by_cid[cid] = str(r["node_id"])

    edge_id_to_idx: dict[str, int] = dict(base_feats.get("edge_id_to_idx") or {})
    if len(edge_id_to_idx) != len(edge_rows):
        edge_id_to_idx = {str(r["edge_id"]): i for i, r in enumerate(edge_rows)}

    my_rows = [
        (int(edge_id_to_idx[str(r["edge_id"])]), str(r["edge_id"]), r)
        for r in edge_rows
        if int(edge_id_to_idx[str(r["edge_id"])]) % max(1, int(num_shards)) == int(shard_rank)
    ]

    done_map: dict[str, tuple[int, float, list[float], str]] = {}
    if resume and Path(shard_out).is_file():
        prev = torch.load(shard_out, map_location="cpu", weights_only=False)
        for idx, eid, sv, sp, lbl in zip(
            prev["indices"], prev["edge_ids"], prev["s_uv"], prev["stance_probs"], prev["pred_label"]
        ):
            done_map[str(eid)] = (int(idx), float(sv), [float(x) for x in sp], str(lbl))

    todo = [item for item in my_rows if item[1] not in done_map]
    adapter = StanceV2Adapter(ckpt_dir, batch_size=batch_size, max_length=max_length) if todo else None

    shard_out.parent.mkdir(parents=True, exist_ok=True)
    if todo and adapter is not None:
        chunk_sz = 5000
        for start in range(0, len(todo), chunk_sz):
            sub = todo[start : start + chunk_sz]
            roots = [text_by_nid.get(root_by_cid.get(str(it[2]["cascade_id"]), ""), "") for it in sub]
            parents = [text_by_nid.get(str(it[2]["source_id"]), "") for it in sub]
            replies = [text_by_nid.get(str(it[2]["target_id"]), "") for it in sub]
            out = adapter.score_pairs(parents, replies, root_texts=roots, batch_size=batch_size, lang=lang)
            for j, it in enumerate(sub):
                done_map[it[1]] = (
                    it[0],
                    float(out["s_uv"][j]),
                    [float(x) for x in out["stance_probs"][j]],
                    str(out["pred_label"][j]),
                )
            _write_shard_payload(shard_out, done_map, elapsed=time.perf_counter() - t0)
            elapsed_now = max(1e-3, time.perf_counter() - t0)
            scored_now = min(len(todo), start + len(sub))
            print(
                f"  [shard {shard_rank}/{num_shards}] scored {len(done_map)}/{len(my_rows)} edges "
                f"({float(scored_now) / elapsed_now:.1f} e/s, elapsed={elapsed_now:.1f}s)",
                flush=True,
            )
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        _write_shard_payload(shard_out, done_map, elapsed=time.perf_counter() - t0)

    return {
        "shard_rank": int(shard_rank),
        "num_shards": int(num_shards),
        "total_shard_edges": len(my_rows),
        "newly_scored": len(todo),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "shard_out": str(shard_out),
    }


def _write_shard_payload(
    shard_out: Path,
    done_map: Mapping[str, tuple[int, float, list[float], str]],
    *,
    elapsed: float,
) -> None:
    ordered = sorted(done_map.items(), key=lambda kv: kv[1][0])
    payload = {
        "edge_ids": [kv[0] for kv in ordered],
        "indices": [kv[1][0] for kv in ordered],
        "s_uv": [kv[1][1] for kv in ordered],
        "stance_probs": [kv[1][2] for kv in ordered],
        "pred_label": [kv[1][3] for kv in ordered],
        "elapsed_sec": round(float(elapsed), 2),
    }
    torch.save(payload, shard_out)


def merge_scored_shards_to_feature_bank(
    *,
    src_dir: Path,
    dst_dir: Path,
    shard_glob: str,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Merge scored shards into `--dst-dir/nlp_features.pt`, preserving existing `h_uv`."""
    import shutil

    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    if src_path.resolve() == dst_path.resolve():
        raise ValueError("dst_dir must differ from src_dir to keep v1 features untouched.")

    nodes_tbl, edges_tbl = load_cascade_parquet(src_path, validate=True)
    base_feats = torch.load(src_path / "nlp_features.pt", map_location="cpu", weights_only=False)
    node_rows = nodes_tbl.to_pylist()
    edge_rows = edges_tbl.to_pylist()
    num_edges = len(edge_rows)

    edge_id_to_idx: dict[str, int] = dict(base_feats.get("edge_id_to_idx") or {})
    if len(edge_id_to_idx) != num_edges:
        edge_id_to_idx = {str(r["edge_id"]): i for i, r in enumerate(edge_rows)}

    shard_files = sorted(Path(p) for p in glob.glob(shard_glob))
    if not shard_files:
        raise FileNotFoundError(f"No shard files matched: {shard_glob}")

    s_by_eid: dict[str, float] = {}
    lbl_by_eid: dict[str, str] = {}
    for sf in shard_files:
        blob = torch.load(sf, map_location="cpu", weights_only=False)
        for eid, sv, lbl in zip(blob["edge_ids"], blob["s_uv"], blob["pred_label"]):
            s_by_eid[str(eid)] = float(max(-1.0, min(1.0, sv)))
            lbl_by_eid[str(eid)] = str(lbl)

    missing = [str(r["edge_id"]) for r in edge_rows if str(r["edge_id"]) not in s_by_eid]
    if missing:
        raise ValueError(f"Incomplete shards: missing {len(missing)} / {num_edges} edges (e.g. {missing[:3]}).")

    base_edge_attr = base_feats["edge_attr"].clone().to(dtype=torch.float32)
    h_arr = base_edge_attr[:, 1].numpy()
    s_arr = np.zeros((num_edges,), dtype=np.float32)

    edge_stance: dict[str, float] = {}
    edge_hostility: dict[str, float] = {}
    edge_pred_label: dict[str, str] = {}
    edge_oppose_flag: dict[str, bool] = {}

    for eid, idx in edge_id_to_idx.items():
        sv = float(s_by_eid[eid])
        hv = float(max(0.0, min(1.0, float(h_arr[idx]))))
        lbl = str(lbl_by_eid[eid])
        s_arr[idx] = sv
        edge_stance[eid] = sv
        edge_hostility[eid] = hv
        edge_pred_label[eid] = lbl
        edge_oppose_flag[eid] = lbl == "oppose"

    new_edge_attr = torch.stack(
        [torch.from_numpy(s_arr), base_edge_attr[:, 1]], dim=-1
    ).to(dtype=torch.float32)

    root_by_cid: dict[str, str] = {}
    for r in node_rows:
        cid = str(r["cascade_id"])
        if bool(r.get("is_root")) or cid not in root_by_cid:
            root_by_cid[cid] = str(r["node_id"])
    node_root_stance = _compute_bfs_root_stance(edge_rows, root_by_cid, edge_stance)

    payload: dict[str, Any] = {
        "dataset": f"{base_feats.get('dataset', src_path.name)}_v2",
        "lang": str(base_feats.get("lang") or "vi"),
        "edge_dim": 2,
        "k_horizon_metadata": int(base_feats.get("k_horizon_metadata", 20)),
        "min_total_replies_extracted": int(base_feats.get("min_total_replies_extracted", 25)),
        "node_backbone": base_feats.get("node_backbone", "uitnlp/visobert"),
        "node_pooling": base_feats.get("node_pooling", "ancestor_span_pool"),
        "node_embeddings": base_feats["node_embeddings"],
        "node_id_to_idx": dict(base_feats["node_id_to_idx"]),
        "edge_attr": new_edge_attr,
        "teacher_edge_attr": new_edge_attr.clone(),
        "edge_id_to_idx": edge_id_to_idx,
        "edge_stance": edge_stance,
        "teacher_edge_stance": dict(edge_stance),
        "edge_hostility": edge_hostility,
        "teacher_edge_hostility": dict(edge_hostility),
        "edge_oppose_flag": edge_oppose_flag,
        "teacher_edge_oppose_flag": dict(edge_oppose_flag),
        "edge_pred_label": edge_pred_label,
        "teacher_edge_pred_label": dict(edge_pred_label),
        "node_root_stance": node_root_stance,
        "teacher_node_root_stance": dict(node_root_stance),
        "label_provenance": {
            "edge_source": "cloud_v2_stance_preserved_hostility",
            "stance_ckpt_dir": str(ckpt_dir) if ckpt_dir else "sharded",
            "hostility_preserved_from": str(src_path),
        },
    }
    for opt_key in ("node_embedding_valid_mask", "eligible_edge_mask", "node_features_770", "eligible_cascade_ids"):
        if opt_key in base_feats:
            payload[opt_key] = base_feats[opt_key]

    validate_feature_tensors(payload)

    dst_path.mkdir(parents=True, exist_ok=True)
    for fname in ("nodes.parquet", "edges.parquet", "topic_splits.json"):
        sf = src_path / fname
        if sf.is_file():
            shutil.copy2(sf, dst_path / fname)
    torch.save(payload, dst_path / "nlp_features.pt")

    stance_counts = {lbl: int(sum(1 for v in edge_pred_label.values() if v == lbl)) for lbl in STANCE_LABELS}
    return {
        "src_dir": str(src_path),
        "dst_dir": str(dst_path),
        "num_edges": num_edges,
        "num_shards_merged": len(shard_files),
        "stance_counts": stance_counts,
        "mean_hostility_preserved": float(base_edge_attr[:, 1].mean().item()) if num_edges else 0.0,
        "mean_abs_stance": float(np.abs(s_arr).mean()) if num_edges else 0.0,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Cloud QLoRA & Large NLI Stance V2 Trainer / Evaluator / Scorer.")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval-vn", action="store_true")
    parser.add_argument("--eval-en", action="store_true")
    parser.add_argument("--score-corpus", action="store_true")
    parser.add_argument("--merge-shards", action="store_true")
    parser.add_argument("--backend", choices=("qwen_qlora", "encoder"), default="qwen_qlora")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--lang", choices=("vi", "en"), default="vi")
    parser.add_argument("--train-json", type=Path, default=Path("data/interim/vn_v2_frontier_teacher_train_6k.json"))
    parser.add_argument("--extra-train-json", type=Path, default=None)
    parser.add_argument("--rumoureval-dir", type=Path, default=Path("data/raw/rumoureval2019"))
    parser.add_argument("--eval-split", choices=("dev", "test"), default="test")
    parser.add_argument("--splits-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/qwen7b_vn_lora_6k"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/qwen7b_vn_lora_6k"))
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--src-dir", type=Path, default=Path("data/processed/vn"))
    parser.add_argument("--dst-dir", type=Path, default=Path("data/processed/vn_v2"))
    parser.add_argument("--shard-out", type=Path, default=Path("scratch/shard_0.pt"))
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-glob", type=str, default="scratch/shard_*.pt")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.train:
        res = train_stance_v2_model(
            backend=args.backend,
            model_name=args.model_name,
            lang=args.lang,
            train_json=args.train_json,
            extra_train_json=args.extra_train_json,
            rumoureval_dir=args.rumoureval_dir,
            splits_json=args.splits_json,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            max_length=int(args.max_length or 320),
            seed=args.seed,
        )
    elif args.eval_vn:
        res = evaluate_vn_stance_v2(
            ckpt_dir=args.ckpt_dir,
            output_json=args.output_json or Path("results/results_gate2_vn_qwen7b_qlora_6k.json"),
            batch_size=max(4, args.batch_size),
            max_length=args.max_length,
        )
    elif args.eval_en:
        res = evaluate_en_stance_v2(
            ckpt_dir=args.ckpt_dir,
            rumoureval_dir=args.rumoureval_dir,
            split=args.eval_split,
            output_json=args.output_json or Path("results/results_gate2_en_v2_rumoureval.json"),
            batch_size=max(4, args.batch_size),
            max_length=args.max_length,
        )
    elif args.score_corpus:
        res = score_corpus_shard(
            src_dir=args.src_dir,
            ckpt_dir=args.ckpt_dir,
            shard_out=args.shard_out,
            shard_rank=args.shard_rank,
            num_shards=args.num_shards,
            batch_size=max(4, args.batch_size),
            max_length=int(args.max_length or 256),
            resume=not bool(args.no_resume),
        )
    elif args.merge_shards:
        res = merge_scored_shards_to_feature_bank(
            src_dir=args.src_dir,
            dst_dir=args.dst_dir,
            shard_glob=args.shard_glob,
            ckpt_dir=args.ckpt_dir,
        )
    else:
        parser.print_help()
        return
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
