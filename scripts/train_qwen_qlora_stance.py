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
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset, Sampler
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


def _resolve_load_in_4bit(model_name: str, load_in_4bit: bool | None) -> bool:
    """Default to FP16 LoRA (False) for <=4B models and 4-bit QLoRA (True) for larger models."""
    if load_in_4bit is not None:
        return bool(load_in_4bit)
    low = str(model_name or "").lower()
    if any(tag in low for tag in ("0.5b", "1.5b", "1.7b", "3b", "4b")):
        return False
    return True


def _format_stance_prompt_body(
    r: str,
    p: str,
    v: str,
    *,
    lang: str = "vi",
    deduplicate_root: bool = True,
) -> str:
    omit_root = bool(deduplicate_root and (not r or (bool(p) and r[:100] == p[:100])))
    lines: list[str] = []
    if str(lang).lower().startswith("en"):
        lines.append(
            "Classify the REPLY stance toward the PARENT post "
            "(A=Support/Agree, B=Neutral/Query/Comment, C=Oppose/Deny)."
        )
        if not omit_root:
            lines.append(f"Root: {r}")
        lines.append(f"Parent: {p}")
        lines.append(f"Reply: {v}")
        lines.append("Answer (A/B/C):")
    else:
        lines.append(
            "Phân loại lập trường của BÌNH LUẬN đối với BÀI TRẢ LỜI TRỰC TIẾP "
            "(A=Tán thành/Đồng ý kể cả khi cùng chửi bên thứ 3, B=Trung lập/Hỏi/Không rõ, C=Phản đối/Bác bỏ)."
        )
        if not omit_root:
            lines.append(f"Bài gốc: {r}")
        lines.append(f"Bài trả lời trực tiếp: {p}")
        lines.append(f"Bình luận: {v}")
        lines.append("Trả lời 1 chữ cái (A/B/C):")
    return "\n".join(lines)


def format_stance_prompt(
    root: str,
    parent: str,
    reply: str,
    lang: str = "vi",
    *,
    deduplicate_root: bool = True,
) -> str:
    """Format compact single-token stance classification prompt ending with `(A/B/C):`."""
    r = normalize_social_text(root or "", lang=lang)[:180]
    p = normalize_social_text(parent or "", lang=lang)[:280]
    v = normalize_social_text(reply or "", lang=lang)[:280]
    return _format_stance_prompt_body(r, p, v, lang=lang, deduplicate_root=deduplicate_root)


def _apply_chat_template_if_enabled(prompt: str, tokenizer: Any, use_chat_template: bool) -> str:
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return prompt
    messages = [{"role": "user", "content": prompt}]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return str(rendered)


def _count_tokens(text: str, tokenizer: Any) -> int:
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(text))


def _max_fitting_prefix(text: str, max_check_fn: Any) -> str:
    """Binary-search longest prefix of `text` satisfying `max_check_fn(prefix)`."""
    if not text or max_check_fn(text):
        return text
    if not max_check_fn(""):
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if max_check_fn(text[:mid]):
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip()


def _build_qwen_prompt_safe(
    root: str,
    parent: str,
    reply: str,
    *,
    tokenizer: Any,
    lang: str,
    max_length: int,
    use_chat_template: bool = True,
    deduplicate_root: bool = True,
) -> str:
    """Build Qwen prompt (+ ChatML template) shrinking root->parent->reply so suffix is NEVER truncated."""
    max_len = max(1, int(max_length))
    char_cap = max(320, max_len * 6)
    r_cur = normalize_social_text(root or "", lang=lang)[:char_cap]
    p_cur = normalize_social_text(parent or "", lang=lang)[:char_cap]
    v_cur = normalize_social_text(reply or "", lang=lang)[:char_cap]

    def _render(r_t: str, p_t: str, v_t: str) -> str:
        body = _format_stance_prompt_body(r_t, p_t, v_t, lang=lang, deduplicate_root=deduplicate_root)
        return _apply_chat_template_if_enabled(body, tokenizer, use_chat_template)

    rendered = _render(r_cur, p_cur, v_cur)
    if _count_tokens(rendered, tokenizer) <= max_len:
        return rendered

    overhead = _count_tokens(_render("", "", ""), tokenizer)
    content_budget = max(0, max_len - overhead)
    reply_floor = max(1, content_budget // 2) if content_budget > 0 else 0

    # 1. Shrink root first
    if r_cur and _count_tokens(rendered, tokenizer) > max_len:
        r_cur = _max_fitting_prefix(
            r_cur, lambda cand: _count_tokens(_render(cand, p_cur, v_cur), tokenizer) <= max_len
        )
        rendered = _render(r_cur, p_cur, v_cur)

    # 2. Shrink parent while protecting >=50% of remaining content budget for reply
    if p_cur and _count_tokens(rendered, tokenizer) > max_len:
        v_toks = _count_tokens(v_cur, tokenizer)
        protected_v = min(v_toks, reply_floor)
        max_p_toks = max(0, content_budget - protected_v)
        if _count_tokens(_render(r_cur, "", v_cur), tokenizer) <= max_len:
            p_cur = _max_fitting_prefix(
                p_cur, lambda cand: _count_tokens(_render(r_cur, cand, v_cur), tokenizer) <= max_len
            )
        elif _count_tokens(p_cur, tokenizer) > max_p_toks:
            p_cur = _max_fitting_prefix(
                p_cur, lambda cand: _count_tokens(cand, tokenizer) <= max_p_toks
            )
        rendered = _render(r_cur, p_cur, v_cur)

    # 3. Shrink reply only after root & parent budget constraints
    if v_cur and _count_tokens(rendered, tokenizer) > max_len:
        v_cur = _max_fitting_prefix(
            v_cur, lambda cand: _count_tokens(_render(r_cur, p_cur, cand), tokenizer) <= max_len
        )
        rendered = _render(r_cur, p_cur, v_cur)

    # 4. Final safety net if BPE boundary slightly exceeded max_len
    if p_cur and _count_tokens(rendered, tokenizer) > max_len:
        p_cur = _max_fitting_prefix(
            p_cur, lambda cand: _count_tokens(_render(r_cur, cand, v_cur), tokenizer) <= max_len
        )
        rendered = _render(r_cur, p_cur, v_cur)
    if v_cur and _count_tokens(rendered, tokenizer) > max_len:
        v_cur = _max_fitting_prefix(
            v_cur, lambda cand: _count_tokens(_render(r_cur, p_cur, cand), tokenizer) <= max_len
        )
        rendered = _render(r_cur, p_cur, v_cur)

    return rendered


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
    """Run CausalLM backbone and slice final non-pad hidden state via 3-row `lm_head` (fallback to `.logits`)."""
    last_pos = attention_mask.long().sum(dim=1).clamp(min=1) - 1
    abc_list = [int(x) for x in abc_token_ids]

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None) or getattr(base, "transformer", None)
    lm_head = getattr(base, "lm_head", None) or (
        model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    )
    lm_weight = getattr(lm_head, "weight", None)
    if (
        backbone is not None
        and callable(backbone)
        and lm_head is not None
        and isinstance(lm_weight, torch.Tensor)
        and lm_weight.ndim == 2
        and abc_list
        and int(lm_weight.shape[0]) > max(abc_list)
    ):
        h_out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0]
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        last_h = hidden[batch_idx, last_pos]
        idx_t = torch.as_tensor(abc_list, dtype=torch.long, device=lm_weight.device)
        w_sub = lm_weight.index_select(0, idx_t)
        lm_bias = getattr(lm_head, "bias", None)
        b_sub = (
            lm_bias.index_select(0, idx_t).to(device=w_sub.device, dtype=w_sub.dtype)
            if isinstance(lm_bias, torch.Tensor)
            else None
        )
        return F.linear(last_h.to(device=w_sub.device, dtype=w_sub.dtype), w_sub, b_sub)

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits if hasattr(out, "logits") else out["logits"]
    batch_idx = torch.arange(logits.size(0), device=logits.device)
    token_logits = logits[batch_idx, last_pos]
    idx_t = torch.as_tensor(abc_list, dtype=torch.long, device=logits.device)
    return token_logits.index_select(dim=-1, index=idx_t)


def filter_rumoureval_against_pheme(
    rows: Sequence[Mapping[str, Any]],
    *,
    pheme_dir: Path = Path("data/processed/pheme"),
    exclude_splits: Sequence[str] = ("val", "test"),
    exclude_all_pheme: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop RumourEval rows overlapping PHEME nodes (by ID or normalized text) to prevent leakage."""
    p_dir = Path(pheme_dir)
    nodes_path = p_dir / "nodes.parquet"
    if not nodes_path.is_file():
        raise FileNotFoundError(f"PHEME nodes.parquet not found: {nodes_path}")

    excluded_topics: set[str] = set()
    if not exclude_all_pheme:
        splits_path = p_dir / "topic_splits.json"
        if not splits_path.is_file():
            raise FileNotFoundError(f"PHEME topic_splits.json not found: {splits_path}")
        sp = load_topic_splits_json(splits_path)
        for sp_name in exclude_splits:
            excluded_topics.update(str(t) for t in sp.get(str(sp_name), []))

    excluded_ids: set[str] = set()
    excluded_texts: set[str] = set()
    nodes_tbl = pq.read_table(nodes_path)
    for row in nodes_tbl.to_pylist():
        topic_id = str(row.get("topic_id") or "").strip()
        if not exclude_all_pheme and topic_id not in excluded_topics:
            continue
        nid = str(row.get("node_id") or "").strip()
        if nid:
            excluded_ids.add(nid)
            excluded_ids.add(nid.split("_")[-1])
        norm_txt = normalize_social_text(str(row.get("text") or ""), lang="en").strip()
        if norm_txt:
            excluded_texts.add(norm_txt)

    kept: list[dict[str, Any]] = []
    dropped_by_id = 0
    dropped_by_text = 0
    id_fields = ("id", "edge_id", "reply_id", "source_id", "cascade_id", "thread_id")
    for raw in rows:
        cand_ids = [str(raw.get(k) or "").strip() for k in id_fields]
        if any(cid and cid in excluded_ids for cid in cand_ids):
            dropped_by_id += 1
            continue
        norm_reply = normalize_social_text(str(raw.get("reply_text") or ""), lang="en").strip()
        if norm_reply and norm_reply in excluded_texts:
            dropped_by_text += 1
            continue
        kept.append(dict(raw))

    stats: dict[str, Any] = {
        "pheme_dir": str(p_dir),
        "exclude_splits": [str(s) for s in exclude_splits],
        "exclude_all_pheme": bool(exclude_all_pheme),
        "excluded_pheme_ids_count": len(excluded_ids),
        "excluded_pheme_texts_count": len(excluded_texts),
        "total_input": len(rows),
        "kept": len(kept),
        "dropped": len(rows) - len(kept),
        "dropped_by_id": dropped_by_id,
        "dropped_by_text": dropped_by_text,
    }
    return kept, stats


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


class _LengthBucketBatchSampler(Sampler[list[int]]):
    """Bucket indices by approximate length to minimize padding, shuffling buckets per epoch."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        *,
        seed: int = 42,
        mega_batch_mult: int = 20,
    ) -> None:
        self.lengths = [int(x) for x in lengths]
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.mega_batch_mult = max(1, int(mega_batch_mult))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size) if self.lengths else 0

    def __iter__(self):
        n = len(self.lengths)
        if n == 0:
            return
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(n))
        rng.shuffle(indices)
        mega_size = self.batch_size * self.mega_batch_mult
        batches: list[list[int]] = []
        for start in range(0, n, mega_size):
            mega = indices[start : start + mega_size]
            mega.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(mega), self.batch_size):
                batches.append(mega[b_start : b_start + self.batch_size])
        rng.shuffle(batches)
        for batch_indices in batches:
            yield batch_indices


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
    use_chat_template: bool = True,
    deduplicate_root: bool = True,
) -> dict[str, torch.Tensor]:
    max_len = max(1, int(max_length))
    if backend == "qwen_qlora":
        _prepare_tokenizer_for_qwen(tokenizer)
        prompts = [
            _build_qwen_prompt_safe(
                str(r.get("root_text") or ""),
                str(r.get("parent_text") or ""),
                str(r.get("reply_text") or ""),
                tokenizer=tokenizer,
                lang=lang,
                max_length=max_len,
                use_chat_template=use_chat_template,
                deduplicate_root=deduplicate_root,
            )
            for r in rows
        ]
        enc = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}

    contexts: list[str] = []
    replies: list[str] = []
    reply_max_toks = max(16, max_len - 16) if max_len > 24 else max(1, max_len // 2)
    for r in rows:
        r_txt = normalize_social_text(str(r.get("root_text") or ""), lang=lang)[:240]
        p_txt = normalize_social_text(str(r.get("parent_text") or ""), lang=lang)[:320]
        v_txt = normalize_social_text(str(r.get("reply_text") or ""), lang=lang)[: max_len * 4]
        if hasattr(tokenizer, "encode") and _count_tokens(v_txt, tokenizer) > reply_max_toks:
            v_txt = _max_fitting_prefix(
                v_txt, lambda cand: _count_tokens(cand, tokenizer) <= reply_max_toks
            )
        omit_root = bool(deduplicate_root and (not r_txt or (bool(p_txt) and r_txt[:100] == p_txt[:100])))
        if omit_root:
            contexts.append(f"[PARENT] {p_txt}")
        else:
            contexts.append(f"[ROOT] {r_txt} [PARENT] {p_txt}")
        replies.append(v_txt)
    try:
        enc = tokenizer(
            contexts,
            replies,
            padding=True,
            truncation="only_first",
            max_length=max_len,
            return_tensors="pt",
        )
    except (TypeError, ValueError):
        enc = tokenizer(
            contexts,
            replies,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
    return {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}


def _build_training_model_and_tok(
    *,
    backend: str,
    model_name: str,
    device: torch.device,
    compute_dtype: torch.dtype,
    load_in_4bit: bool | None = None,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: Sequence[str] | None = None,
) -> tuple[Any, Any, list[int] | None, list[int]]:
    tok = load_tokenizer_safe(model_name)
    if backend == "qwen_qlora":
        _prepare_tokenizer_for_qwen(tok)
        abc_ids = resolve_abc_token_ids(tok)
        resolved_4bit = _resolve_load_in_4bit(model_name, load_in_4bit)
        targets = (
            [str(m).strip() for m in lora_target_modules if str(m).strip()]
            if lora_target_modules
            else ["q_proj", "k_proj", "v_proj", "o_proj"]
        )
        if device.type == "cuda" and torch.cuda.is_available() and resolved_4bit:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_cfg,
                device_map={"": int(device.index or 0)},
                torch_dtype=compute_dtype,
            )
            base_model.config.use_cache = False
            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
            lora_cfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                bias="none",
                target_modules=targets,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg)
        elif device.type == "cuda" and torch.cuda.is_available():
            from peft import LoraConfig, get_peft_model

            base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=compute_dtype)
            base_model.config.use_cache = False
            if hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
            lora_cfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                bias="none",
                target_modules=targets,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg).to(device)
        else:
            from peft import LoraConfig, get_peft_model

            base_model = AutoModelForCausalLM.from_pretrained(model_name)
            base_model.config.use_cache = False
            lora_cfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                bias="none",
                target_modules=targets,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg).to(device)
        for p in model.parameters():
            if p.requires_grad and p.data.dtype != torch.float32:
                p.data = p.data.float()
        return model, tok, abc_ids, [0, 1, 2]

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, ignore_mismatched_sizes=True, torch_dtype=torch.float32
    ).float().to(device)
    remap = resolve_nli_label_remap(model.config)
    return model, tok, None, remap


def _calibrate_neutral_bias(val_logits: torch.Tensor, val_trues: Sequence[int]) -> tuple[float, tuple[float, float]]:
    if val_logits.numel() == 0:
        return 0.0, (0.0, 0.0)
    best_bias = 0.0
    best_score = (-2.0, -2.0)
    for step_idx in range(51):
        cand_bias = round(-2.0 + 0.1 * step_idx, 2)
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
    pheme_dir: Path = Path("data/processed/pheme"),
    exclude_all_pheme: bool = False,
    pheme_depth1_only: bool = False,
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
    load_in_4bit: bool | None = None,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_target_modules: Sequence[str] | None = None,
    use_class_weights: bool | None = None,
    use_chat_template: bool = True,
    deduplicate_root: bool = True,
    eval_every_half_epoch: bool = True,
) -> dict[str, Any]:
    """Train Single-Token QLoRA/FP16-LoRA or Large Encoder stance model with strict zero-leakage checks."""
    seed_everything(seed)
    resolved_model = model_name or (
        QWEN25_7B_MODEL_NAME if backend == "qwen_qlora" else DEBERTA_V3_LARGE_MNLI_NAME
    )
    resolved_4bit = _resolve_load_in_4bit(resolved_model, load_in_4bit)
    resolved_targets = (
        [str(m).strip() for m in lora_target_modules if str(m).strip()]
        if lora_target_modules
        else ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    resolved_class_weights = (
        bool(use_class_weights)
        if use_class_weights is not None
        else bool(str(lang).lower().startswith("en"))
    )

    pheme_filter_meta: dict[str, Any] | None = None
    extra_rows: list[dict[str, Any]] = []
    if str(lang).lower().startswith("en"):
        extracted = download_and_extract_rumoureval(rumoureval_dir, split="train")
        raw_re_train = load_rumoureval_sdqc_pairs(extracted, split="train")
        raw_re_dev = load_rumoureval_sdqc_pairs(extracted, split="dev")
        p_dir = Path(pheme_dir)
        if (p_dir / "nodes.parquet").is_file():
            raw_re_train, train_flt = filter_rumoureval_against_pheme(
                raw_re_train,
                pheme_dir=p_dir,
                exclude_splits=("val", "test"),
                exclude_all_pheme=exclude_all_pheme,
            )
            raw_re_dev, dev_flt = filter_rumoureval_against_pheme(
                raw_re_dev,
                pheme_dir=p_dir,
                exclude_splits=("val", "test"),
                exclude_all_pheme=exclude_all_pheme,
            )
            pheme_filter_meta = {
                "enabled": True,
                "pheme_dir": str(p_dir),
                "exclude_all_pheme": bool(exclude_all_pheme),
                "train": train_flt,
                "dev": dev_flt,
            }
        else:
            pheme_filter_meta = {
                "enabled": False,
                "reason": "pheme_nodes_parquet_missing",
                "pheme_dir": str(p_dir),
            }
        re_train = [_normalize_row_record(r) for r in raw_re_train]
        re_dev = [_normalize_row_record(r) for r in raw_re_dev]
        if extra_train_json is not None and Path(extra_train_json).is_file():
            raw_extra = json.loads(Path(extra_train_json).read_text(encoding="utf-8"))
            extra_rows = [_normalize_row_record(r) for r in raw_extra]
            verify_zero_leakage_rows(
                extra_rows,
                splits_json=splits_json or (p_dir / "topic_splits.json"),
                forbidden_audit_csvs=(),
            )
            if pheme_depth1_only:
                filtered_extra: list[dict[str, Any]] = []
                for r in extra_rows:
                    rn = normalize_social_text(str(r.get("root_text") or ""), lang="en").strip()
                    pn = normalize_social_text(str(r.get("parent_text") or ""), lang="en").strip()
                    if not rn or rn == pn or pn.startswith(rn):
                        filtered_extra.append(r)
                extra_rows = filtered_extra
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

    if not inner_train:
        raise ValueError("No training rows remain after filtering.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = _resolve_backend_amp(backend, resolved_model, device)
    model, tok, abc_ids, label_remap = _build_training_model_and_tok(
        backend=backend,
        model_name=resolved_model,
        device=device,
        compute_dtype=amp_dtype if use_amp else torch.float16,
        load_in_4bit=resolved_4bit,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_target_modules=resolved_targets,
    )

    def _collate(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        enc = _encode_batch_for_backend(
            batch,
            tokenizer=tok,
            backend=backend,
            lang=lang,
            max_length=max_length,
            use_chat_template=use_chat_template,
            deduplicate_root=deduplicate_root,
        )
        t_probs = torch.tensor([b["stance_probs"] for b in batch], dtype=torch.float32)
        t_lbl = torch.tensor([int(b["stance_idx"]) for b in batch], dtype=torch.long)
        return {**enc, "t_probs": t_probs, "t_lbl": t_lbl}

    train_lengths = [
        len(str(r.get("parent_text") or ""))
        + len(str(r.get("reply_text") or ""))
        + (0 if (deduplicate_root and str(r.get("root_text") or "")[:100] == str(r.get("parent_text") or "")[:100]) else len(str(r.get("root_text") or "")))
        for r in inner_train
    ]
    train_sampler = _LengthBucketBatchSampler(
        train_lengths, batch_size=max(1, int(batch_size)), seed=seed
    )
    train_loader = DataLoader(_StancePairDataset(inner_train), batch_sampler=train_sampler, collate_fn=_collate)
    val_loader = DataLoader(_StancePairDataset(inner_val), batch_size=max(1, int(batch_size) * 2), shuffle=False, collate_fn=_collate)

    w_ce_t: torch.Tensor | None = None
    if resolved_class_weights:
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

    def _run_validation(epoch_tag: float, train_loss_avg: float) -> None:
        nonlocal best_score, best_val_logits, best_val_trues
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
        stat = {"epoch": float(epoch_tag), "train_loss": float(train_loss_avg), "val_kappa": vk, "val_macro_f1": vf1}
        history.append(stat)
        print(f"  [epoch {epoch_tag:.1f}/{n_epochs}] train_loss={stat['train_loss']:.4f} val_kappa={vk:.4f} val_macro_f1={vf1:.4f}", flush=True)

        if (vk, vf1) >= best_score:
            best_score = (vk, vf1)
            best_val_logits = val_logits_cat
            best_val_trues = val_trues
            model.save_pretrained(out_path)
            if hasattr(tok, "save_pretrained"):
                tok.save_pretrained(out_path)

    non_finite_streak = 0
    for epoch in range(1, n_epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        seen_samples = 0
        opt_step = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        half_batch = n_batches // 2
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

            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                non_finite_streak += 1
                optimizer.zero_grad(set_to_none=True)
                limit = 10 if use_scaler else 3
                if non_finite_streak >= limit:
                    raise FloatingPointError(
                        f"Aborting {backend} training after {non_finite_streak} consecutive non-finite losses."
                    )
                continue
            non_finite_streak = 0

            scaler.scale(loss / float(accum)).backward()
            total_loss += loss_val * len(t_lbl)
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
            if eval_every_half_epoch and n_batches >= 2 and batch_idx == half_batch:
                _run_validation(float(epoch) - 0.5, total_loss / float(max(1, seen_samples)))
                model.train()

        _run_validation(float(epoch), total_loss / float(max(1, len(inner_train))))

    best_bias, best_cal = _calibrate_neutral_bias(best_val_logits, best_val_trues)
    meta: dict[str, Any] = {
        "backend": backend,
        "base_model": resolved_model,
        "lang": lang,
        "max_length": int(max_length),
        "load_in_4bit": bool(resolved_4bit),
        "use_chat_template": bool(use_chat_template),
        "deduplicate_root": bool(deduplicate_root),
        "use_class_weights": bool(resolved_class_weights),
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "lora_target_modules": resolved_targets,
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
    if pheme_filter_meta is not None:
        meta["pheme_leakage_filter"] = pheme_filter_meta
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
        self.use_chat_template = bool(self.meta.get("use_chat_template", True))
        self.deduplicate_root = bool(self.meta.get("deduplicate_root", True))
        self.load_in_4bit = (
            bool(self.meta["load_in_4bit"])
            if "load_in_4bit" in self.meta
            else _resolve_load_in_4bit(self.base_model, None)
        )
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
            if self.device.type == "cuda" and torch.cuda.is_available() and self.load_in_4bit:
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
            elif self.device.type == "cuda" and torch.cuda.is_available():
                base = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=self.amp_dtype)
                peft_model = PeftModel.from_pretrained(base, self.ckpt_dir)
                self.model = peft_model.merge_and_unload().to(self.device)
            else:
                base = AutoModelForCausalLM.from_pretrained(base_name)
                peft_model = PeftModel.from_pretrained(base, self.ckpt_dir)
                if hasattr(peft_model, "merge_and_unload"):
                    self.model = peft_model.merge_and_unload().to(self.device)
                else:
                    self.model = peft_model.to(self.device)
            self.label_remap = [0, 1, 2]
        else:
            self.abc_ids = None
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.ckpt_dir, torch_dtype=torch.float32
            ).float().to(self.device)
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
                (len(str(root_texts[i])) if root_texts is not None else 0)
                + len(str(parent_texts[i]))
                + len(str(reply_texts[i])),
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
                rows,
                tokenizer=self.tok,
                backend=self.backend,
                lang=eff_lang,
                max_length=self.max_length,
                use_chat_template=self.use_chat_template,
                deduplicate_root=self.deduplicate_root,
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

    eligible_mask = base_feats.get("eligible_edge_mask")
    teacher_edge_stance = base_feats.get("teacher_edge_stance")
    use_mask = (
        isinstance(eligible_mask, torch.Tensor)
        and eligible_mask.ndim == 1
        and int(eligible_mask.shape[0]) == len(edge_rows)
    )
    use_teacher_subset = (
        not use_mask
        and isinstance(teacher_edge_stance, Mapping)
        and len(teacher_edge_stance) < len(edge_rows)
    )

    todo: list[tuple[int, str, dict[str, Any]]] = []
    skipped_ineligible = 0
    for idx, eid, row in my_rows:
        if eid in done_map:
            continue
        is_eligible = True
        if use_mask:
            is_eligible = bool(eligible_mask[idx].item())
        elif use_teacher_subset:
            is_eligible = eid in teacher_edge_stance
        if not is_eligible:
            done_map[eid] = (idx, 0.0, [0.0, 1.0, 0.0], "neutral")
            skipped_ineligible += 1
        else:
            todo.append((idx, eid, row))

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
                f"({float(scored_now) / elapsed_now:.1f} e/s, skipped_ineligible={skipped_ineligible}, elapsed={elapsed_now:.1f}s)",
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
        "skipped_ineligible_edges": int(skipped_ineligible),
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
    overwrite_teacher: bool = False,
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

    has_existing_teacher = ("teacher_edge_attr" in base_feats) or ("teacher_edge_stance" in base_feats)
    write_new_teacher = bool(overwrite_teacher) or (not has_existing_teacher)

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
        "edge_id_to_idx": edge_id_to_idx,
        "edge_stance": edge_stance,
        "edge_hostility": edge_hostility,
        "edge_oppose_flag": edge_oppose_flag,
        "edge_pred_label": edge_pred_label,
        "node_root_stance": node_root_stance,
        "label_provenance": {
            "edge_source": "cloud_v2_stance_preserved_hostility",
            "stance_ckpt_dir": str(ckpt_dir) if ckpt_dir else "sharded",
            "hostility_preserved_from": str(src_path),
            "teacher_overwritten": bool(overwrite_teacher),
        },
    }
    if write_new_teacher:
        base_t_stance = base_feats.get("teacher_edge_stance")
        if isinstance(base_t_stance, dict) and 0 < len(base_t_stance) < num_edges:
            eligible_t_eids = set(str(k) for k in base_t_stance.keys())
            t_edge_attr = new_edge_attr.clone()
            for eid_k, idx_k in edge_id_to_idx.items():
                if eid_k not in eligible_t_eids:
                    t_edge_attr[idx_k] = 0.0
            base_t_roots = base_feats.get("teacher_node_root_stance")
            eligible_t_targets = (
                set(str(k) for k in base_t_roots.keys())
                if isinstance(base_t_roots, dict) and base_t_roots
                else None
            )
            payload["teacher_edge_attr"] = t_edge_attr
            payload["teacher_edge_stance"] = {k: v for k, v in edge_stance.items() if k in eligible_t_eids}
            payload["teacher_edge_hostility"] = {k: v for k, v in edge_hostility.items() if k in eligible_t_eids}
            payload["teacher_edge_oppose_flag"] = {k: v for k, v in edge_oppose_flag.items() if k in eligible_t_eids}
            payload["teacher_edge_pred_label"] = {k: v for k, v in edge_pred_label.items() if k in eligible_t_eids}
            payload["teacher_node_root_stance"] = (
                {k: v for k, v in node_root_stance.items() if k in eligible_t_targets}
                if eligible_t_targets is not None
                else dict(node_root_stance)
            )
        else:
            payload["teacher_edge_attr"] = new_edge_attr.clone()
            payload["teacher_edge_stance"] = dict(edge_stance)
            payload["teacher_edge_hostility"] = dict(edge_hostility)
            payload["teacher_edge_oppose_flag"] = dict(edge_oppose_flag)
            payload["teacher_edge_pred_label"] = dict(edge_pred_label)
            payload["teacher_node_root_stance"] = dict(node_root_stance)
    else:
        for t_key in (
            "teacher_edge_attr",
            "teacher_edge_stance",
            "teacher_edge_hostility",
            "teacher_edge_oppose_flag",
            "teacher_edge_pred_label",
            "teacher_node_root_stance",
        ):
            if t_key in base_feats:
                val = base_feats[t_key]
                payload[t_key] = val.clone() if isinstance(val, torch.Tensor) else dict(val)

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
        "teacher_overwritten": bool(overwrite_teacher),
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
    parser.add_argument("--pheme-dir", type=Path, default=Path("data/processed/pheme"))
    parser.add_argument("--exclude-all-pheme", action="store_true")
    parser.add_argument("--pheme-depth1-only", action="store_true")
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
    parser.add_argument("--load-in-4bit", dest="load_in_4bit", action="store_true", default=None)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-target-modules", nargs="+", default=None)
    parser.add_argument("--class-weights", dest="use_class_weights", action="store_true", default=None)
    parser.add_argument("--no-class-weights", dest="use_class_weights", action="store_false")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--no-deduplicate-root", action="store_true")
    parser.add_argument("--no-eval-half-epoch", action="store_true")
    parser.add_argument("--src-dir", type=Path, default=Path("data/processed/vn"))
    parser.add_argument("--dst-dir", type=Path, default=Path("data/processed/vn_v2"))
    parser.add_argument("--shard-out", type=Path, default=Path("scratch/shard_0.pt"))
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-glob", type=str, default="scratch/shard_*.pt")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--overwrite-teacher", action="store_true")
    args = parser.parse_args()

    parsed_targets: list[str] | None = None
    if args.lora_target_modules:
        parsed_targets = [
            tok.strip()
            for item in args.lora_target_modules
            for tok in str(item).split(",")
            if tok.strip()
        ]

    if args.train:
        res = train_stance_v2_model(
            backend=args.backend,
            model_name=args.model_name,
            lang=args.lang,
            train_json=args.train_json,
            extra_train_json=args.extra_train_json,
            rumoureval_dir=args.rumoureval_dir,
            pheme_dir=args.pheme_dir,
            exclude_all_pheme=bool(args.exclude_all_pheme),
            pheme_depth1_only=bool(args.pheme_depth1_only),
            splits_json=args.splits_json,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            max_length=int(args.max_length or 320),
            seed=args.seed,
            load_in_4bit=args.load_in_4bit,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_target_modules=parsed_targets,
            use_class_weights=args.use_class_weights,
            use_chat_template=not bool(args.no_chat_template),
            deduplicate_root=not bool(args.no_deduplicate_root),
            eval_every_half_epoch=not bool(args.no_eval_half_epoch),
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
            overwrite_teacher=bool(args.overwrite_teacher),
        )
    else:
        parser.print_help()
        return
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
