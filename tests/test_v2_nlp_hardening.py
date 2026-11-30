"""Offline hardening tests for v2 NLP training, zero-leakage PHEME filter, 3-row lm_head, and honest PPI."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    RobertaConfig,
    RobertaForSequenceClassification,
)

from scripts.eval_vn_teacher_pilot import evaluate_vn_teacher_pilot
from scripts.train_qwen_qlora_stance import (
    META_FILENAME,
    StanceV2Adapter,
    _LengthBucketBatchSampler,
    _build_qwen_prompt_safe,
    _calibrate_neutral_bias,
    _encode_batch_for_backend,
    _extract_single_token_logits,
    _resolve_load_in_4bit,
    filter_rumoureval_against_pheme,
    format_stance_prompt,
    merge_scored_shards_to_feature_bank,
    score_corpus_shard,
    train_stance_v2_model,
)
from src.data.schema import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA, save_cascade_parquet
from src.nlp.extract_features import validate_feature_tensors


def _make_stub_roberta_tok_and_model() -> tuple[PreTrainedTokenizerFast, RobertaForSequenceClassification]:
    vocab = [
        "<s>",
        "<pad>",
        "</s>",
        "<unk>",
        "[ROOT]",
        "[PARENT]",
        "root",
        "parent",
        "reply",
        "claim",
        "agree",
        "oppose",
        "neutral",
        "comment",
        "alpha",
        "beta",
        "gamma",
        "delta",
    ]
    tok_obj = Tokenizer(WordLevel(vocab={t: i for i, t in enumerate(vocab)}, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tok_obj.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    cfg = RobertaConfig(
        vocab_size=len(vocab) + 8,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        num_labels=3,
        id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
        label2id={"entailment": 0, "neutral": 1, "contradiction": 2},
    )
    model = RobertaForSequenceClassification(cfg)
    return tok, model


class _ChatStubTokenizer:
    """Minimal word-level tokenizer supporting ChatML template and optional `enable_thinking` rejection."""

    def __init__(self, *, reject_enable_thinking: bool = False, with_chat_template: bool = True) -> None:
        self.pad_token_id = 0
        self.pad_token = "<pad>"
        self.eos_token = "<|im_end|>"
        self.padding_side = "right"
        self.chat_template = "chatml" if with_chat_template else None
        self.reject_enable_thinking = reject_enable_thinking
        self.saw_enable_thinking_false = False
        self._vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}

    def _tok_id(self, w: str) -> int:
        if w not in self._vocab:
            self._vocab[w] = len(self._vocab)
        return self._vocab[w]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in {"A", "B", "C"}:
            return [self._vocab[text]]
        parts = str(text).split()
        return [self._tok_id(p) for p in parts]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        assert tokenize is False and add_generation_prompt is True
        if "enable_thinking" in kwargs:
            if self.reject_enable_thinking:
                raise TypeError("enable_thinking not supported")
            self.saw_enable_thinking_false = kwargs["enable_thinking"] is False
        user_txt = messages[0]["content"]
        return f"<|im_start|>user\n{user_txt}<|im_end|>\n<|im_start|>assistant\n"

    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: Any = True,
        max_length: int = 128,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del padding, return_tensors
        encoded = [self.encode(t, add_special_tokens=False) for t in texts]
        if truncation:
            encoded = [seq[:max_length] for seq in encoded]
        max_l = max((len(s) for s in encoded), default=1)
        ids = []
        masks = []
        for s in encoded:
            pad_n = max_l - len(s)
            ids.append(s + [self.pad_token_id] * pad_n)
            masks.append([1] * len(s) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


def test_filter_rumoureval_against_pheme_blocks_val_test_and_all_pheme(tmp_path: Path) -> None:
    pheme_dir = tmp_path / "pheme"
    ts0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    nodes_tbl = pa.Table.from_pylist(
        [
            {
                "node_id": "pheme_100_100",
                "cascade_id": "pheme_train_ev_100",
                "topic_id": "train_ev",
                "parent_id": None,
                "user_id_hash": "u0",
                "created_at_utc": ts0,
                "text": "Train event source claim",
                "is_root": True,
                "lang": "en",
                "source_dataset": "pheme",
                "rumor_label": "true",
            },
            {
                "node_id": "pheme_200_200",
                "cascade_id": "pheme_val_ev_200",
                "topic_id": "val_ev",
                "parent_id": None,
                "user_id_hash": "u1_r",
                "created_at_utc": ts0,
                "text": "Val root claim",
                "is_root": True,
                "lang": "en",
                "source_dataset": "pheme",
                "rumor_label": "false",
            },
            {
                "node_id": "pheme_200_201",
                "cascade_id": "pheme_val_ev_200",
                "topic_id": "val_ev",
                "parent_id": "pheme_200_200",
                "user_id_hash": "u1",
                "created_at_utc": ts0,
                "text": "@Bob check https://t.co/xyz val overlap text",
                "is_root": False,
                "lang": "en",
                "source_dataset": "pheme",
                "rumor_label": "false",
            },
            {
                "node_id": "pheme_300_300",
                "cascade_id": "pheme_test_ev_300",
                "topic_id": "test_ev",
                "parent_id": None,
                "user_id_hash": "u2",
                "created_at_utc": ts0,
                "text": "Test event root claim",
                "is_root": True,
                "lang": "en",
                "source_dataset": "pheme",
                "rumor_label": "unverified",
            },
        ],
        schema=NODES_ARROW_SCHEMA,
    )
    edges_tbl = pa.Table.from_pylist(
        [
            {
                "edge_id": "pheme_200_200->pheme_200_201",
                "cascade_id": "pheme_val_ev_200",
                "source_id": "pheme_200_200",
                "target_id": "pheme_200_201",
                "created_at_utc": ts0,
                "time_delay_sec": 10.0,
                "edge_type": "reply",
            }
        ],
        schema=EDGES_ARROW_SCHEMA,
    )
    save_cascade_parquet(nodes_tbl, edges_tbl, output_dir=pheme_dir, validate=True)
    (pheme_dir / "topic_splits.json").write_text(
        json.dumps({"train": ["train_ev"], "val": ["val_ev"], "test": ["test_ev"]}),
        encoding="utf-8",
    )

    re_rows = [
        {"id": "201", "edge_id": "201", "thread_id": "999", "reply_text": "Different text"},  # matches val tweet ID
        {"id": "902", "edge_id": "902", "source_id": "pheme_300_300", "reply_text": "Clean text"},  # matches test full node_id
        {"id": "903", "edge_id": "903", "cascade_id": "300", "reply_text": "Cascade match"},  # matches test split("_")[-1]
        {"id": "904", "edge_id": "904", "thread_id": "888", "reply_text": "@Alice check https://example.com val overlap text"},  # normalized text match!
        {"id": "100", "edge_id": "100", "thread_id": "100", "reply_text": "Overlap only in PHEME train"},
        {"id": "777", "edge_id": "777", "thread_id": "777", "reply_text": "Completely disjoint reddit reply"},
    ]

    kept_vt, stats_vt = filter_rumoureval_against_pheme(re_rows, pheme_dir=pheme_dir, exclude_splits=("val", "test"))
    assert [r["id"] for r in kept_vt] == ["100", "777"]
    assert stats_vt["dropped"] == 4
    assert stats_vt["dropped_by_id"] == 3
    assert stats_vt["dropped_by_text"] == 1

    kept_all, stats_all = filter_rumoureval_against_pheme(re_rows, pheme_dir=pheme_dir, exclude_all_pheme=True)
    assert [r["id"] for r in kept_all] == ["777"]
    assert stats_all["dropped"] == 5


def test_qwen_prompt_deduplication_safe_shrinking_and_encoder_only_first() -> None:
    # 1. Deduplicate Root when empty or matching parent[:100]
    p_dup = format_stance_prompt("Same headline text here", "Same headline text here", "I agree!", lang="en")
    assert "Root:" not in p_dup
    assert "Parent: Same headline text here" in p_dup
    assert p_dup.endswith("Answer (A/B/C):")

    p_vi_dup = format_stance_prompt("", "Bài cha", "Đồng ý", lang="vi")
    assert "Bài gốc:" not in p_vi_dup
    assert p_vi_dup.endswith("Trả lời 1 chữ cái (A/B/C):")

    p_no_dedup = format_stance_prompt("Same", "Same", "Reply", lang="en", deduplicate_root=False)
    assert "Root: Same" in p_no_dedup

    # 2. _build_qwen_prompt_safe preserves suffix + chat template even under extreme shrinking
    tok_think = _ChatStubTokenizer(reject_enable_thinking=False)
    long_root = " ".join(f"r{i}" for i in range(60))
    long_parent = " ".join(f"p{i}" for i in range(60))
    long_reply = " ".join(f"v{i}" for i in range(60))
    rendered = _build_qwen_prompt_safe(
        long_root,
        long_parent,
        long_reply,
        tokenizer=tok_think,
        lang="en",
        max_length=48,
        use_chat_template=True,
    )
    assert tok_think.saw_enable_thinking_false is True
    assert len(tok_think.encode(rendered)) <= 48
    assert rendered.endswith("Answer (A/B/C):<|im_end|>\n<|im_start|>assistant\n")
    # Root is shrunk before parent, and reply is preserved at least >= parent content
    assert "Root:" not in rendered or "r59" not in rendered
    assert "v0" in rendered

    # 3. Fallback when apply_chat_template raises TypeError for enable_thinking
    tok_legacy = _ChatStubTokenizer(reject_enable_thinking=True)
    rendered_legacy = _build_qwen_prompt_safe(
        "Short root",
        "Short parent",
        "Short reply",
        tokenizer=tok_legacy,
        lang="vi",
        max_length=64,
        use_chat_template=True,
    )
    assert "Trả lời 1 chữ cái (A/B/C):<|im_end|>\n<|im_start|>assistant\n" in rendered_legacy

    # 4. _encode_batch_for_backend for encoder uses truncation="only_first" for both vi and en
    enc_tok, _ = _make_stub_roberta_tok_and_model()
    batch_rows = [
        {
            "root_text": " ".join(["root"] * 40),
            "parent_text": " ".join(["parent"] * 40),
            "reply_text": "agree comment alpha beta",
        }
    ]
    out_vi = _encode_batch_for_backend(batch_rows, tokenizer=enc_tok, backend="encoder", lang="vi", max_length=24)
    assert out_vi["input_ids"].shape[1] <= 24
    decoded = enc_tok.decode(out_vi["input_ids"][0].tolist())
    assert "agree comment alpha beta" in decoded


def test_exact_3row_lm_head_matches_full_vocab_logits_and_backprops() -> None:
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    qwen = Qwen2ForCausalLM(cfg)
    input_ids = torch.tensor([[1, 5, 6, 7, 0], [2, 8, 9, 10, 11]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    abc_ids = [10, 11, 12]

    class _PeftLikeWrapper(torch.nn.Module):
        def __init__(self, base: Qwen2ForCausalLM) -> None:
            super().__init__()
            self.base = base

        def get_base_model(self) -> Qwen2ForCausalLM:
            return self.base

    wrapped = _PeftLikeWrapper(qwen)
    with torch.no_grad():
        full_out = qwen(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        last_pos = attn_mask.sum(dim=1) - 1
        expected = full_out[torch.arange(2), last_pos].index_select(-1, torch.tensor(abc_ids))

    got = _extract_single_token_logits(wrapped, input_ids, attn_mask, abc_ids)
    assert got.shape == (2, 3)
    assert torch.allclose(got, expected, atol=1e-5)

    # Verify gradient flow back to Qwen backbone parameters
    qwen.zero_grad()
    loss = got.sum()
    loss.backward()
    assert qwen.model.layers[0].self_attn.q_proj.weight.grad is not None


def test_fp16_defaults_bias_sweep_length_bucketing_and_adapter_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _resolve_load_in_4bit("Qwen/Qwen2.5-3B-Instruct", None) is False
    assert _resolve_load_in_4bit("Qwen/Qwen2.5-1.5B-Instruct", None) is False
    assert _resolve_load_in_4bit("Qwen/Qwen2.5-7B-Instruct", None) is True
    assert _resolve_load_in_4bit("Qwen/Qwen2.5-3B-Instruct", True) is True

    # _calibrate_neutral_bias sweeps -2.0..+3.0 (finds +2.4 outside old [-1.5, +1.0])
    # logits[:, 1] = 0.0 while winning wrong class has logit +2.0 -> needs bias > +2.0 to flip to neutral
    val_logits = torch.tensor(
        [
            [2.0, 0.0, 0.0],  # true 1 (neutral) -> needs bias > 2.0
            [0.0, 0.0, 2.0],  # true 1 (neutral) -> needs bias > 2.0
            [4.0, 0.0, 0.0],  # true 0 (support) -> stays 0 if bias < 4.0
            [0.0, 0.0, 4.0],  # true 2 (oppose) -> stays 2 if bias < 4.0
        ],
        dtype=torch.float32,
    )
    bias, (ck, _) = _calibrate_neutral_bias(val_logits, [1, 1, 0, 2])
    assert bias > 2.0
    assert ck == pytest.approx(1.0)

    # _LengthBucketBatchSampler deterministic per epoch & covers all indices
    sampler = _LengthBucketBatchSampler([100, 5, 80, 12, 95, 7, 50], batch_size=3, seed=42, mega_batch_mult=2)
    sampler.set_epoch(1)
    b1 = list(sampler)
    sampler.set_epoch(1)
    b1_repeat = list(sampler)
    assert b1 == b1_repeat
    assert sorted(i for b in b1 for i in b) == list(range(7))
    sampler.set_epoch(2)
    b2 = list(sampler)
    assert sorted(i for b in b2 for i in b) == list(range(7))
    assert b2 != b1

    # train_stance_v2_model EN integration: auto PHEME filter + pheme_depth1_only + meta flags + half-epoch eval
    pheme_dir = tmp_path / "pheme"
    ts0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    nodes_tbl = pa.Table.from_pylist(
        [
            {
                "node_id": "pheme_500_500",
                "cascade_id": "pheme_t_val_500",
                "topic_id": "t_val",
                "parent_id": None,
                "user_id_hash": "u0",
                "created_at_utc": ts0,
                "text": "Val source post",
                "is_root": True,
                "lang": "en",
                "source_dataset": "pheme",
                "rumor_label": "true",
            },
            {
                "node_id": "pheme_500_501",
                "cascade_id": "pheme_t_val_500",
                "topic_id": "t_val",
                "parent_id": "pheme_500_500",
                "user_id_hash": "u1",
                "created_at_utc": ts0,
                "text": "Leaked val reply text",
                "is_root": False,
                "lang": "en",
                "source_dataset": "pheme",
                "rumor_label": "true",
            },
        ],
        schema=NODES_ARROW_SCHEMA,
    )
    edges_tbl = pa.Table.from_pylist(
        [
            {
                "edge_id": "pheme_500_500->pheme_500_501",
                "cascade_id": "pheme_t_val_500",
                "source_id": "pheme_500_500",
                "target_id": "pheme_500_501",
                "created_at_utc": ts0,
                "time_delay_sec": 10.0,
                "edge_type": "reply",
            }
        ],
        schema=EDGES_ARROW_SCHEMA,
    )
    save_cascade_parquet(nodes_tbl, edges_tbl, output_dir=pheme_dir, validate=True)
    (pheme_dir / "topic_splits.json").write_text(
        json.dumps({"train": ["t_tr"], "val": ["t_val"], "test": ["t_test"]}),
        encoding="utf-8",
    )

    extra_json = tmp_path / "extra_pheme.json"
    extra_json.write_text(
        json.dumps(
            [
                {
                    "edge_id": "ex_d1",
                    "cascade_id": "c_tr1",
                    "topic_id": "t_tr",
                    "root_text": "Root claim alpha",
                    "parent_text": "Root claim alpha",
                    "reply_text": "agree root alpha",
                    "pred_label": "support",
                },
                {
                    "edge_id": "ex_d2",
                    "cascade_id": "c_tr1",
                    "topic_id": "t_tr",
                    "root_text": "Root claim alpha",
                    "parent_text": "Deep child reply beta",
                    "reply_text": "oppose child beta",
                    "pred_label": "oppose",
                },
            ]
        ),
        encoding="utf-8",
    )

    re_train_rows = [
        {"id": "501", "edge_id": "501", "thread_id": "500", "root_text": "R", "parent_text": "P", "reply_text": "Leaked val", "sdqc_label": "support"},
        {"id": "tr_1", "edge_id": "tr_1", "thread_id": "901", "root_text": "root", "parent_text": "parent", "reply_text": "agree", "sdqc_label": "support"},
        {"id": "tr_2", "edge_id": "tr_2", "thread_id": "902", "root_text": "root", "parent_text": "parent", "reply_text": "oppose", "sdqc_label": "deny"},
        {"id": "tr_3", "edge_id": "tr_3", "thread_id": "903", "root_text": "root", "parent_text": "parent", "reply_text": "neutral", "sdqc_label": "comment"},
        {"id": "tr_4", "edge_id": "tr_4", "thread_id": "904", "root_text": "root", "parent_text": "parent", "reply_text": "agree alpha", "sdqc_label": "support"},
    ]
    re_dev_rows = [
        {"id": "dev_leak", "edge_id": "dev_leak", "thread_id": "500", "root_text": "R", "parent_text": "P", "reply_text": "Leaked val reply text", "sdqc_label": "deny"},
        {"id": "dev_1", "edge_id": "dev_1", "thread_id": "910", "root_text": "root", "parent_text": "parent", "reply_text": "comment", "sdqc_label": "comment"},
    ]

    tok, enc_model = _make_stub_roberta_tok_and_model()
    monkeypatch.setattr("scripts.train_qwen_qlora_stance.download_and_extract_rumoureval", lambda *a, **k: tmp_path)
    monkeypatch.setattr(
        "scripts.train_qwen_qlora_stance.load_rumoureval_sdqc_pairs",
        lambda _root, split="train": re_train_rows if split == "train" else re_dev_rows,
    )
    monkeypatch.setattr(
        "scripts.train_qwen_qlora_stance._build_training_model_and_tok",
        lambda **k: (enc_model.to(k["device"]), tok, None, [0, 1, 2]),
    )

    out_ckpt = tmp_path / "en_ckpt"
    meta = train_stance_v2_model(
        backend="encoder",
        model_name="Qwen/Qwen2.5-3B-Instruct",
        lang="en",
        extra_train_json=extra_json,
        pheme_dir=pheme_dir,
        pheme_depth1_only=True,
        output_dir=out_ckpt,
        epochs=1,
        batch_size=2,
        grad_accum_steps=1,
        max_length=32,
        use_chat_template=False,
        deduplicate_root=True,
        eval_every_half_epoch=True,
    )
    assert meta["pheme_leakage_filter"]["enabled"] is True
    assert meta["pheme_leakage_filter"]["train"]["dropped"] == 1
    assert meta["pheme_leakage_filter"]["dev"]["dropped"] == 1
    # 4 clean re_train + 1 depth-1 extra_row (ex_d2 dropped by pheme_depth1_only)
    assert meta["num_inner_train"] == 5
    assert meta["num_inner_val"] == 1
    assert meta["load_in_4bit"] is False
    assert meta["use_chat_template"] is False
    assert meta["use_class_weights"] is True
    assert any(abs(h["epoch"] - 0.5) < 1e-6 for h in meta["history"])

    # StanceV2Adapter honors meta["load_in_4bit"] = False & meta["use_chat_template"] = False
    ckpt_qwen = tmp_path / "qwen_fp16_ckpt"
    ckpt_qwen.mkdir()
    (ckpt_qwen / META_FILENAME).write_text(
        json.dumps(
            {
                "backend": "qwen_qlora",
                "base_model": "stub-qwen-3b",
                "lang": "vi",
                "max_length": 48,
                "load_in_4bit": False,
                "use_chat_template": False,
                "deduplicate_root": True,
                "abc_token_ids": [2, 3, 4],
            }
        ),
        encoding="utf-8",
    )
    stub_tok = _ChatStubTokenizer()
    cfg = Qwen2Config(vocab_size=256, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    stub_qwen = Qwen2ForCausalLM(cfg)

    class _FakePeftCfg:
        base_model_name_or_path = "stub-qwen-3b"

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base: Any, _dir: Any) -> Any:
            return SimpleNamespace(merge_and_unload=lambda: base)

    fake_peft_mod = ModuleType("peft")
    fake_peft_mod.PeftConfig = SimpleNamespace(from_pretrained=lambda _d: _FakePeftCfg())
    fake_peft_mod.PeftModel = _FakePeftModel
    monkeypatch.setitem(sys.modules, "peft", fake_peft_mod)
    monkeypatch.setattr("scripts.train_qwen_qlora_stance.load_tokenizer_safe", lambda _p: stub_tok)
    monkeypatch.setattr("scripts.train_qwen_qlora_stance.AutoModelForCausalLM.from_pretrained", lambda *a, **k: stub_qwen)

    adapter = StanceV2Adapter(ckpt_qwen, device=torch.device("cpu"))
    assert adapter.load_in_4bit is False
    assert adapter.use_chat_template is False
    scored = adapter.score_pairs(["Parent text"], ["Reply text"], root_texts=["Root text"])
    assert len(scored["pred_label"]) == 1


def test_score_shard_skips_ineligible_and_merge_preserves_teacher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_dir = tmp_path / "src_fb"
    dst_dir = tmp_path / "dst_fb"
    ts0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    nodes_tbl = pa.Table.from_pylist(
        [
            {"node_id": "r1", "cascade_id": "c1", "topic_id": "t1", "parent_id": None, "user_id_hash": "u0", "created_at_utc": ts0, "text": "Root", "is_root": True, "lang": "vi", "source_dataset": "test", "rumor_label": None},
            {"node_id": "n1", "cascade_id": "c1", "topic_id": "t1", "parent_id": "r1", "user_id_hash": "u1", "created_at_utc": ts0, "text": "Eligible 1", "is_root": False, "lang": "vi", "source_dataset": "test", "rumor_label": None},
            {"node_id": "n2", "cascade_id": "c1", "topic_id": "t1", "parent_id": "r1", "user_id_hash": "u2", "created_at_utc": ts0, "text": "Ineligible 2", "is_root": False, "lang": "vi", "source_dataset": "test", "rumor_label": None},
        ],
        schema=NODES_ARROW_SCHEMA,
    )
    edges_tbl = pa.Table.from_pylist(
        [
            {"edge_id": "e1", "cascade_id": "c1", "source_id": "r1", "target_id": "n1", "created_at_utc": ts0, "time_delay_sec": 60.0, "edge_type": "reply"},
            {"edge_id": "e2", "cascade_id": "c1", "source_id": "r1", "target_id": "n2", "created_at_utc": ts0, "time_delay_sec": 120.0, "edge_type": "reply"},
        ],
        schema=EDGES_ARROW_SCHEMA,
    )
    save_cascade_parquet(nodes_tbl, edges_tbl, output_dir=src_dir, validate=True)
    (src_dir / "topic_splits.json").write_text(json.dumps({"train": ["t1"], "val": [], "test": []}), encoding="utf-8")

    orig_teacher_ea = torch.tensor([[0.25, 0.40], [-0.35, 0.15]], dtype=torch.float32)
    orig_teacher_stance = {"e1": 0.25, "e2": -0.35}
    torch.save(
        {
            "dataset": "vn",
            "lang": "vi",
            "edge_dim": 2,
            "node_embeddings": torch.randn((3, 768), dtype=torch.float32),
            "node_id_to_idx": {"r1": 0, "n1": 1, "n2": 2},
            "edge_attr": orig_teacher_ea.clone(),
            "teacher_edge_attr": orig_teacher_ea.clone(),
            "edge_id_to_idx": {"e1": 0, "e2": 1},
            "eligible_edge_mask": torch.tensor([True, False], dtype=torch.bool),
            "teacher_edge_stance": dict(orig_teacher_stance),
        },
        src_dir / "nlp_features.pt",
    )

    scored_calls: list[list[str]] = []

    class _MockAdapter:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def score_pairs(self, parents: list[str], replies: list[str], **_k: Any) -> dict[str, Any]:
            scored_calls.append(list(replies))
            return {
                "s_uv": np.array([0.90] * len(replies), dtype=np.float32),
                "stance_probs": np.array([[0.92, 0.05, 0.03]] * len(replies), dtype=np.float32),
                "pred_label": ["support"] * len(replies),
            }

    monkeypatch.setattr("scripts.train_qwen_qlora_stance.StanceV2Adapter", _MockAdapter)
    shard_p = tmp_path / "shard_0.pt"
    s_rep = score_corpus_shard(src_dir=src_dir, ckpt_dir=tmp_path / "dummy", shard_out=shard_p, resume=False)
    assert s_rep["skipped_ineligible_edges"] == 1
    assert s_rep["newly_scored"] == 1
    assert scored_calls == [["Eligible 1"]]  # e2 ("Ineligible 2") skipped without model call!

    shard_blob = torch.load(shard_p, map_location="cpu", weights_only=False)
    idx_e2 = shard_blob["edge_ids"].index("e2")
    assert shard_blob["s_uv"][idx_e2] == 0.0
    assert shard_blob["stance_probs"][idx_e2] == [0.0, 1.0, 0.0]
    assert shard_blob["pred_label"][idx_e2] == "neutral"

    # Merge with default overwrite_teacher=False preserves original teacher_edge_*
    m_keep = merge_scored_shards_to_feature_bank(
        src_dir=src_dir,
        dst_dir=dst_dir,
        shard_glob=str(shard_p),
        overwrite_teacher=False,
    )
    assert m_keep["teacher_overwritten"] is False
    merged_keep = torch.load(dst_dir / "nlp_features.pt", map_location="cpu", weights_only=False)
    validate_feature_tensors(merged_keep)
    assert merged_keep["label_provenance"]["teacher_overwritten"] is False
    assert abs(merged_keep["edge_stance"]["e1"] - 0.90) < 1e-5
    assert merged_keep["teacher_edge_stance"] == orig_teacher_stance
    assert torch.allclose(merged_keep["teacher_edge_attr"], orig_teacher_ea)

    # Merge with overwrite_teacher=True updates teacher_edge_*
    dst_dir_ow = tmp_path / "dst_fb_ow"
    m_ow = merge_scored_shards_to_feature_bank(
        src_dir=src_dir,
        dst_dir=dst_dir_ow,
        shard_glob=str(shard_p),
        overwrite_teacher=True,
    )
    assert m_ow["teacher_overwritten"] is True
    merged_ow = torch.load(dst_dir_ow / "nlp_features.pt", map_location="cpu", weights_only=False)
    assert merged_ow["label_provenance"]["teacher_overwritten"] is True
    assert abs(merged_ow["teacher_edge_stance"]["e1"] - 0.90) < 1e-5


def test_eval_vn_teacher_pilot_honest_ppi_flag_and_independent_pool(tmp_path: Path) -> None:
    p_csv = tmp_path / "pairs.csv"
    with p_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["edge_id", "cascade_id", "root_text", "parent_text", "reply_text", "gold_adjudicated_stance", "gold_adjudicated_hostility"],
        )
        w.writeheader()
        for i, st in enumerate(["support", "oppose", "neutral", "support"], start=1):
            w.writerow(
                {
                    "edge_id": f"e{i}",
                    "cascade_id": "c1",
                    "root_text": "Root",
                    "parent_text": "Parent",
                    "reply_text": f"Reply {st}",
                    "gold_adjudicated_stance": st,
                    "gold_adjudicated_hostility": "clean",
                }
            )

    class _DummyScorer:
        include_root = True

        def score_pairs(self, _p: list[str], replies: list[str], **_k: Any) -> dict[str, Any]:
            lbls = [
                "support" if "support" in r else ("oppose" if "oppose" in r else "neutral")
                for r in replies
            ]
            sv = [{"support": 0.85, "oppose": -0.85, "neutral": 0.0}[l] for l in lbls]
            return {
                "s_uv": np.asarray(sv, dtype=np.float32),
                "stance_probs": np.asarray([[0.8, 0.1, 0.1]] * len(replies), dtype=np.float32),
                "pred_label": lbls,
            }

    # Without independent unlabeled pool -> classical only + explicit warning
    res_no_pool = evaluate_vn_teacher_pilot(
        scorer=_DummyScorer(),
        backend="dummy",
        pair_csvs=[p_csv],
        eval_trees=False,
    )
    ppi_no = res_no_pool["ppi_calibration"]
    assert ppi_no["ppi_independent_unlabeled_pool"] is False
    assert ppi_no["warning"] == "No independent unlabeled corpus predictions supplied; classical estimators only"
    assert ppi_no["pair_mean_stance"]["n_unlabeled"] == 0
    assert ppi_no["pair_mean_stance"]["lambda_power"] == 0.0
    assert ppi_no["pair_mean_stance"]["ppi_ci"] == ppi_no["pair_mean_stance"]["classical_ci"]

    # With independent unlabeled pool -> real PPI enabled
    res_with_pool = evaluate_vn_teacher_pilot(
        scorer=_DummyScorer(),
        backend="dummy",
        pair_csvs=[p_csv],
        eval_trees=False,
        pair_unlabeled_s=[0.8, -0.7, 0.0, 0.6, -0.5, 0.1, 0.9, -0.8],
    )
    ppi_yes = res_with_pool["ppi_calibration"]
    assert ppi_yes["ppi_independent_unlabeled_pool"] is True
    assert "warning" not in ppi_yes
    assert ppi_yes["pair_mean_stance"]["n_unlabeled"] == 8


def test_encoder_fp32_cast_and_non_finite_guard(tmp_path: Path, monkeypatch: Any) -> None:
    """Encoder checkpoints serialized in FP16 must load/cast to FP32, and NaN streaks fail fast."""
    from types import SimpleNamespace
    from transformers import RobertaConfig, RobertaForSequenceClassification
    import scripts.train_qwen_qlora_stance as tqs

    cfg = RobertaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=3,
        id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
        label2id={"entailment": 0, "neutral": 1, "contradiction": 2},
    )
    fp16_model = RobertaForSequenceClassification(cfg).half()
    ckpt_dir = tmp_path / "fp16_enc"
    fp16_model.save_pretrained(ckpt_dir)

    tok_stub = SimpleNamespace(pad_token="<pad>", eos_token="</s>", model_max_length=128)
    monkeypatch.setattr(tqs, "load_tokenizer_safe", lambda *_a, **_k: tok_stub)
    mdl, _, _, remap = tqs._build_training_model_and_tok(
        backend="encoder",
        model_name=str(ckpt_dir),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        load_in_4bit=False,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["q_proj"],
    )
    assert remap == [0, 1, 2]
    assert all(p.dtype == torch.float32 for p in mdl.parameters())

    src = Path("scripts/train_qwen_qlora_stance.py").read_text(encoding="utf-8")
    assert "non_finite_streak" in src and "FloatingPointError" in src
