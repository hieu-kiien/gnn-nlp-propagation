"""Offline unit tests for Gate 2 Teachers, PPI Calibration, DEBAGREEMENT loader & EN crawler."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.eval_vn_teacher_pilot import evaluate_vn_teacher_pilot
from scripts.finetune_en_rumoureval_teacher import (
    _compute_sqrt_class_weights,
    _map_sdqc_to_debagreement_idx,
)
from scripts.frontier_teacher_pipeline import parse_compact_frontier_predictions
from src.data.arctic_shift_en import compute_corpus_two_tier_readiness, evaluate_raw_jsonl_contraction
from src.data.arctic_shift_vn import build_vn_cascade_from_thread, crawl_arctic_shift_discussions
from src.data.debagreement_loader import load_debagreement_csv
from src.data.schema import build_edges_table, build_nodes_table, save_cascade_parquet
from src.nlp.dual_edge_scorer import (
    DebagreementStanceTeacherScorer,
    Qwen3TargetAwareTeacherScorer,
    _map_vi_stance_row,
)
from src.nlp.topic_post_analyzer import classify_post_topics, detect_comparative_debate
from src.training.ppi_calibration import ppi_evaluate_stance_and_tree_audit, ppi_mean_ci, ppi_ols_slope_ci


class _FakeTokenizer:
    pad_token_id = 1
    pad_token = "<pad>"
    eos_token = "</s>"
    padding_side = "left"

    def __call__(self, texts_a, texts_b=None, **_kwargs):
        n = len(texts_a)
        rows = []
        for i in range(n):
            txt = f"{texts_a[i]} || {texts_b[i]}" if texts_b is not None else str(texts_a[i])
            low = txt.lower()
            if "totally disagree" in low or "disagree" in low:
                sig = 20
            elif "completely agree" in low or "agree" in low:
                sig = 10
            else:
                sig = 30
            rows.append([sig, len(txt) % 7 + 1])
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}


class _PermutedDebagreementModel(torch.nn.Module):
    """Fake sequence classifier with generic LABEL_0/1/2 ordered dynamically via `perm`."""

    def __init__(self, perm: tuple[int, int, int]) -> None:
        super().__init__()
        # perm = (idx_for_support, idx_for_neutral, idx_for_oppose)
        self.perm = perm
        self.config = SimpleNamespace(
            model_type="roberta",
            num_labels=3,
            max_position_embeddings=514,
            pad_token_id=1,
            id2label={"0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2"},
        )
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, input_ids: torch.Tensor, **_kwargs):
        bsz = int(input_ids.shape[0])
        logits = torch.full((bsz, 3), -4.0, dtype=torch.float32)
        sup_i, neu_i, opp_i = self.perm
        for row_i in range(bsz):
            sig = int(input_ids[row_i, 0].item())
            if sig == 10:
                logits[row_i, sup_i] = 4.0
            elif sig == 20:
                logits[row_i, opp_i] = 4.0
            else:
                logits[row_i, neu_i] = 4.0
        return SimpleNamespace(logits=logits)


class _DegenerateAllNeutralModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="roberta",
            num_labels=3,
            max_position_embeddings=514,
            pad_token_id=1,
            id2label={"0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2"},
        )
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, input_ids: torch.Tensor, **_kwargs):
        bsz = int(input_ids.shape[0])
        logits = torch.zeros((bsz, 3), dtype=torch.float32)
        logits[:, 1] = 5.0
        return SimpleNamespace(logits=logits)


def test_debagreement_label_probe_recovers_permutation_and_fails_on_degenerate() -> None:
    tok = _FakeTokenizer()
    # Permuted: support=2, neutral=1, oppose=0 (classic RoBERTa DEBAGREEMENT 0=disagree,1=neutral,2=agree)
    scorer = DebagreementStanceTeacherScorer(
        model=_PermutedDebagreementModel((2, 1, 0)),
        tokenizer=tok,
        device=torch.device("cpu"),
        use_multi_gpu=False,
    )
    assert (scorer.support_idx, scorer.neutral_idx, scorer.oppose_idx) == (2, 1, 0)
    assert scorer.calibration_probe_probs is not None

    out = scorer.score_pairs(
        ["Claim A", "Claim B", "Claim C"],
        ["I agree 100%", "I disagree strongly", "When was that published?"],
        batch_size=2,
    )
    assert out["pred_label"] == ["support", "oppose", "neutral"]
    assert float(out["s_uv"][0]) > 0.9
    assert float(out["s_uv"][1]) < -0.9
    assert abs(float(out["s_uv"][2])) < 0.05
    np.testing.assert_allclose(out["stance_probs"].sum(axis=1), np.ones(3), atol=1e-5)

    # Shuffled permutation: support=1, neutral=2, oppose=0
    scorer2 = DebagreementStanceTeacherScorer(
        model=_PermutedDebagreementModel((1, 2, 0)),
        tokenizer=tok,
        device=torch.device("cpu"),
        use_multi_gpu=False,
    )
    assert (scorer2.support_idx, scorer2.neutral_idx, scorer2.oppose_idx) == (1, 2, 0)

    with pytest.raises(ValueError, match="calibration probe failed"):
        DebagreementStanceTeacherScorer(
            model=_DegenerateAllNeutralModel(),
            tokenizer=tok,
            device=torch.device("cpu"),
            use_multi_gpu=False,
        )


def test_qwen3_target_aware_scorer_separates_third_party_profanity_and_handles_think_blocks() -> None:
    def _fake_gen(prompts: list[str]) -> list[str]:
        replies = []
        for pr in prompts:
            if "đúng vãi" in pr.lower():
                replies.append(
                    '<think>hidden reasoning</think>\n{"stance":"support","target_of_profanity":"third_party","confidence":0.92}'
                )
            elif "vô lý" in pr.lower():
                replies.append('{"stance":"oppose","target_of_profanity":"parent","confidence":0.88}')
            else:
                replies.append("corrupted non-json fallback text")
        return replies

    scorer = Qwen3TargetAwareTeacherScorer(lang="vi", generate_fn=_fake_gen)
    out = scorer.score_pairs(
        ["Bọn lừa đảo này tệ thật", "Giá đất sẽ tăng", "Họp lúc mấy giờ?"],
        ["Đúng vãi, bọn khốn nạn này chửi chết mẹ tụi nó đi", "Nói vô lý hết sức", "Tối nay nhé"],
        root_texts=["Cảnh báo lừa đảo", "Thị trường BĐS", "Lịch họp"],
        batch_size=2,
    )
    assert out["pred_label"] == ["support", "oppose", "neutral"]
    assert out["target_of_profanity"] == ["third_party", "parent", "none"]
    assert float(out["s_uv"][0]) > 0.85
    assert float(out["s_uv"][1]) < -0.80
    assert abs(float(out["s_uv"][2])) < 1e-6
    assert abs(out["parse_ok_rate"] - (2.0 / 3.0)) < 1e-6


def test_ppi_removes_constant_bias_and_narrows_ci_when_correlated() -> None:
    rng = np.random.default_rng(123)
    y_true_pop = rng.normal(loc=0.55, scale=0.25, size=2000)
    # Biased & noisy ML teacher: constant bias +0.35 + small noise
    f_pop = y_true_pop + 0.35 + rng.normal(loc=0.0, scale=0.05, size=2000)

    y_gold = y_true_pop[:60]
    f_gold = f_pop[:60]
    f_unlab = f_pop[60:]

    res = ppi_mean_ci(y_gold, f_gold, f_unlab, alpha=0.05, power_tune=True)
    # Naive ML is severely biased (~0.90 vs true ~0.55), while PPI recovers ~0.55 with narrower CI
    assert abs(res["naive_ml_mean"] - 0.90) < 0.05
    assert abs(res["ppi_mean"] - float(np.mean(y_true_pop))) < 0.04
    assert res["ci_width_ppi"] < 0.5 * res["ci_width_classical"]
    assert res["lambda_power"] > 0.85

    slope_res = ppi_ols_slope_ci(
        np.arange(40, dtype=float),
        0.5 * np.arange(40, dtype=float),
        0.5 * np.arange(40, dtype=float) + 2.0,
        np.arange(40, 240, dtype=float),
        0.5 * np.arange(40, 240, dtype=float) + 2.0,
    )
    assert abs(slope_res["ppi_slope"] - 0.5) < 1e-4

    bundle = ppi_evaluate_stance_and_tree_audit(
        pair_gold_s=np.where(y_gold > 0.5, 1.0, -1.0),
        pair_pred_s=np.where(f_gold > 0.85, 0.8, -0.8),
        pair_unlabeled_s=np.where(f_unlab > 0.85, 0.8, -0.8),
        tree_gold_polar_norm=np.clip(y_gold[:20], 0.0, 1.0),
        tree_pred_polar=np.clip(f_gold[:20], 0.0, 1.0),
        tree_unlabeled_polar=np.clip(f_unlab[:100], 0.0, 1.0),
    )
    assert "pair_mean_stance" in bundle and "tree_mean_polarization" in bundle


def test_debagreement_csv_loader_and_en_two_tier_readiness(tmp_path: Path) -> None:
    csv_path = tmp_path / "debagree.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["subreddit", "body_parent", "body_child", "label", "author_parent", "author_child", "datetime"],
        )
        w.writeheader()
        w.writerow(
            {
                "subreddit": "politics",
                "body_parent": "We should invest in solar.",
                "body_child": "I completely disagree, nuclear is better.",
                "label": "0",
                "author_parent": "alice",
                "author_child": "bob",
                "datetime": "2024-01-01T12:00:00Z",
            }
        )
        w.writerow(
            {
                "subreddit": "changemyview",
                "body_parent": "Carbon pricing works.",
                "body_child": "Agreed, market incentives help.",
                "label": "2",
                "author_parent": "carol",
                "author_child": "alice",
                "datetime": "2024-01-02T12:00:00Z",
            }
        )
    recs = load_debagreement_csv(csv_path, hash_authors=False)
    assert len(recs) == 2
    assert recs[0]["label_str"] == "oppose" and recs[0]["s_gold"] == -1.0
    assert recs[1]["label_str"] == "support" and recs[1]["s_gold"] == 1.0

    # EN build bypasses Vietnamese diacritics & readiness computes multi-thread user metrics
    base_ts = 1700000000
    all_nodes, all_edges = [], []
    for t_idx in range(2):
        post = {
            "id": f"p{t_idx}",
            "title": f"Debate topic {t_idx}",
            "selftext": "Open English policy discussion.",
            "author": "alice",
            "created_utc": base_ts + t_idx * 1000,
            "subreddit": "changemyview",
        }
        comments = []
        parent_fn = f"t3_p{t_idx}"
        for k in range(26):
            fn = f"t1_c{t_idx}_{k}"
            comments.append(
                {
                    "id": f"c{t_idx}_{k}",
                    "fullname": fn,
                    "link_id": f"t3_p{t_idx}",
                    "parent_id": parent_fn if k < 4 else f"t3_p{t_idx}",
                    "body": f"English comment number {k} discussing evidence and tradeoffs.",
                    "author": "bob" if k % 2 == 0 else f"user_{t_idx}_{k}",
                    "author_hash": "bob" if k % 2 == 0 else f"user_{t_idx}_{k}",
                    "created_utc": base_ts + t_idx * 1000 + (k + 1) * 10,
                }
            )
            parent_fn = fn
        built = build_vn_cascade_from_thread(
            post, comments, lang="en", min_comments=25, min_depth=3, min_vi_ratio=0.0, junk_mode="contract"
        )
        assert built is not None
        all_nodes.extend(built[0])
        all_edges.extend(built[1])

    pdir = tmp_path / "en_parquet"
    save_cascade_parquet(build_nodes_table(all_nodes), build_edges_table(all_edges), output_dir=pdir, validate=True)
    ready = compute_corpus_two_tier_readiness(pdir)
    assert ready["num_cascades"] == 2
    assert ready["multi_thread_users"] >= 2  # alice and bob appear in both cascades
    assert ready["num_directed_user_pairs"] >= 1


def test_raw_jsonl_contraction_eval_and_exclude_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_path = tmp_path / "raw_threads.jsonl"
    post = {
        "id": "x1",
        "title": "Thảo luận giao thông công cộng ở Hà Nội",
        "selftext": "Mọi người thấy tuyến metro thế nào ạ?",
        "author": "op_user",
        "created_utc": 1750000000,
        "subreddit": "vozforums",
    }
    comments = []
    # Make a deleted intermediate ("[deleted]") with 26 valid descendants so prune drops the subtree while contract rescues it
    comments.append(
        {
            "id": "junk1",
            "fullname": "t1_junk1",
            "link_id": "t3_x1",
            "parent_id": "t3_x1",
            "body": "[deleted]",
            "author": "[deleted]",
            "author_hash": None,
            "created_utc": 1750000010,
        }
    )
    parent = "t1_junk1"
    for k in range(26):
        fn = f"t1_ok{k}"
        comments.append(
            {
                "id": f"ok{k}",
                "fullname": fn,
                "link_id": "t3_x1",
                "parent_id": parent if k < 4 else "t3_x1",
                "body": f"Bình luận tiếng Việt có dấu số {k} về tuyến đường sắt đô thị.",
                "author": f"u_{k}",
                "author_hash": f"u_{k}",
                "created_utc": 1750000020 + k * 10,
            }
        )
        parent = fn

    raw_path.write_text(json.dumps({"post": post, "comments": comments}, ensure_ascii=False) + "\n", encoding="utf-8")
    report = evaluate_raw_jsonl_contraction(raw_path, lang="vi", min_comments=25, min_depth=3, min_vi_ratio=0.5)
    assert report["threads_evaluated"] == 1
    assert report["rescued_by_contract"] == 1
    assert report["total_contracted_nodes"] >= 1

    # Also test exclude_existing_parquet skips post x1
    built = build_vn_cascade_from_thread(post, comments, min_comments=25, min_depth=3, min_vi_ratio=0.5, junk_mode="contract")
    assert built is not None
    existing_dir = tmp_path / "existing"
    save_cascade_parquet(build_nodes_table(built[0]), build_edges_table(built[1]), output_dir=existing_dir)

    fetched_pids: list[str] = []

    def _fake_req(_sess, url, *, params, timeout=30):
        if "posts/search" in url:
            if int(params.get("before", 0) or 9999999999) < 1750000000:
                return {"data": []}
            return {"data": [{**post, "num_comments": 27}]}
        fetched_pids.append(str(params.get("link_id")))
        return {"data": []}

    monkeypatch.setattr("src.data.arctic_shift_vn._request_with_retry", _fake_req)
    with pytest.raises(RuntimeError):  # stops with 0 new cascades since x1 was excluded
        crawl_arctic_shift_discussions(
            output_dir=tmp_path / "out",
            subreddits=("vozforums",),
            target_count=1,
            initial_before=1760000000,
            request_delay=0.0,
            exclude_existing_parquet=existing_dir / "nodes.parquet",
        )
    assert fetched_pids == []


def test_eval_vn_teacher_pilot_offline_end_to_end(tmp_path: Path) -> None:
    p_csv = tmp_path / "pairs.csv"
    k_csv = tmp_path / "pairs_machine_key.csv"
    with p_csv.open("w", encoding="utf-8", newline="") as f1, k_csv.open("w", encoding="utf-8", newline="") as f2:
        w1 = csv.DictWriter(
            f1,
            fieldnames=["sample_id", "cascade_id", "edge_id", "root_text", "parent_text", "reply_text", "gold_adjudicated_stance", "gold_adjudicated_hostility"],
        )
        w2 = csv.DictWriter(
            f2,
            fieldnames=["sample_id", "cascade_id", "edge_id", "machine_stance_label", "s_uv", "h_uv", "sampling_weight"],
        )
        w1.writeheader()
        w2.writeheader()
        samples = [
            ("s1", "c1", "e1", "T", "U1", "V1 support", "support", "uncivil"),
            ("s2", "c1", "e2", "T", "U2", "V2 oppose", "oppose", "uncivil"),
            ("s3", "c2", "e3", "T", "U3", "V3 neutral", "neutral", "clean"),
            ("s4", "c2", "e4", "T", "U4", "V4 support", "support", "clean"),
        ]
        for sid, cid, eid, rt, pt, vt, gs, gh in samples:
            w1.writerow(
                {
                    "sample_id": sid,
                    "cascade_id": cid,
                    "edge_id": eid,
                    "root_text": rt,
                    "parent_text": pt,
                    "reply_text": vt,
                    "gold_adjudicated_stance": gs,
                    "gold_adjudicated_hostility": gh,
                }
            )
            w2.writerow(
                {
                    "sample_id": sid,
                    "cascade_id": cid,
                    "edge_id": eid,
                    "machine_stance_label": "oppose",
                    "s_uv": -0.5,
                    "h_uv": 0.8 if gh == "uncivil" else 0.1,
                    "sampling_weight": 1.0,
                }
            )

    def _fake_qwen(prompts: list[str]) -> list[str]:
        res = []
        for p in prompts:
            if "V1 support" in p or "V4 support" in p:
                res.append('{"stance":"support","target_of_profanity":"third_party","confidence":0.9}')
            elif "V2 oppose" in p:
                res.append('{"stance":"oppose","target_of_profanity":"parent","confidence":0.9}')
            else:
                res.append('{"stance":"neutral","target_of_profanity":"none","confidence":0.85}')
        return res

    scorer = Qwen3TargetAwareTeacherScorer(lang="vi", generate_fn=_fake_qwen)
    out_json = tmp_path / "pilot_out.json"
    report = evaluate_vn_teacher_pilot(
        scorer=scorer,
        backend="qwen3",
        pair_csvs=[p_csv],
        eval_trees=False,
        output_json=out_json,
    )
    assert out_json.is_file()
    assert report["pair_metrics_140"]["cohen_kappa_unweighted"] == 1.0
    assert report["pair_metrics_140"]["support_uncivil_slice"]["flipped_to_oppose"] == 0
    assert report["go_no_go"]["pair_cloud_full_pass"] is True


def test_vifactcheck_vianli_and_rumoureval_mapping_helpers() -> None:
    # ViFactCheck: 0=Supported->0, 1=Refuted->2, 2=NEI->1; Evidence preferred over Context
    r0 = _map_vi_stance_row(
        {"Statement": "Khẳng định A", "Evidence": "Bằng chứng A", "Context": "Ngữ cảnh dài", "labels": 0},
        ds_name="tranthaihoa/vifactcheck",
    )
    r1 = _map_vi_stance_row(
        {"Statement": "Khẳng định B", "Evidence": "Bằng chứng B", "Context": "Ngữ cảnh dài", "labels": 1},
        ds_name="tranthaihoa/vifactcheck",
    )
    r2 = _map_vi_stance_row(
        {"Statement": "Khẳng định C", "Evidence": "", "Context": "Ngữ cảnh C", "labels": 2},
        ds_name="tranthaihoa/vifactcheck",
    )
    assert r0 == ("Bằng chứng A", "Khẳng định A", 0)
    assert r1 == ("Bằng chứng B", "Khẳng định B", 2)
    assert r2 == ("Ngữ cảnh C", "Khẳng định C", 1)

    # ViANLI standard NLI mapping
    vn0 = _map_vi_stance_row(
        {"premise": "Trời mưa", "hypothesis": "Đường ướt", "label": "entailment"},
        ds_name="uitnlp/ViANLI",
    )
    vn2 = _map_vi_stance_row(
        {"premise": "Trời nắng", "hypothesis": "Đang mưa to", "label": "contradiction"},
        ds_name="uitnlp/ViANLI",
    )
    assert vn0 == ("Trời mưa", "Đường ướt", 0)
    assert vn2 == ("Trời nắng", "Đang mưa to", 2)

    # RumourEval -> DEBAGREEMENT head mapping {0: oppose, 1: neutral, 2: support}
    assert _map_sdqc_to_debagreement_idx("deny") == 0
    assert _map_sdqc_to_debagreement_idx("query") == 1
    assert _map_sdqc_to_debagreement_idx("comment") == 1
    assert _map_sdqc_to_debagreement_idx("support") == 2

    ws = _compute_sqrt_class_weights([1] * 80 + [0] * 10 + [2] * 10, num_classes=3)
    assert len(ws) == 3
    assert abs(sum(ws) / 3.0 - 1.0) < 1e-6
    assert ws[0] > ws[1] and ws[2] > ws[1]


def test_vnexpress_xe_section_comparative_debate_and_frontier_parser() -> None:
    # VnExpress automotive section must map to policy_traffic, NOT entertainment_media
    top = classify_post_topics(
        "VinFast Kinet và Dat Bike Quantum S1 - cuộc chiến xe máy điện 50 triệu đồng",
        lang="vi",
        article_section="vnexpress, xe, thị trường, trong nước",
        use_nli=False if False else True,  # article_section fast-path ignores NLI
    ) if False else classify_post_topics(
        "VinFast Kinet và Dat Bike Quantum S1 - cuộc chiến xe máy điện 50 triệu đồng",
        lang="vi",
        article_section="vnexpress, xe, thị trường, trong nước",
    )
    assert top["primary_topic_id"] == "policy_traffic"
    assert top["topic_backend"] == "metadata_editorial_section"

    nodes = [
        {"node_id": "t3_v1", "is_root": True, "text": "VinFast Kinet và Dat Bike Quantum S1 - cuộc chiến xe máy điện 50 triệu đồng"},
        {"node_id": "c1", "is_root": False, "text": "Kinet đổi pin nhanh tiện lợi hơn hẳn, trạm VF phủ khắp nơi."},
        {"node_id": "c2", "is_root": False, "text": "Cơ chế đổi pin VF Kinet quá đỉnh, gọn gàng chạy phố rất êm."},
        {"node_id": "c3", "is_root": False, "text": "Tôi chọn Kinet vì đại lý bảo hành VinFast nhiều và tiện."},
        {"node_id": "c4", "is_root": False, "text": "Dat Bike Quantum S1 chạy xa tốt, shipper rất thích vì pin bền."},
        {"node_id": "c5", "is_root": False, "text": "Mình đi Datbike thấy ổn và khỏe, cốp rộng hơn nhiều."},
        {"node_id": "c6", "is_root": False, "text": "Quantum đi xa ngon lành chứ Kinet pin hơi nhỏ."},
        {"node_id": "c7", "is_root": False, "text": "Hóng thêm đánh giá thực tế sau 1 năm sử dụng."},
    ]
    comp = detect_comparative_debate(nodes[0]["text"], nodes)
    assert comp["detected"] is True
    assert comp["camp_a_count"] >= 3
    assert comp["camp_b_count"] >= 3
    assert comp["comparative_y_polar"] > 0.30

    parsed = parse_compact_frontier_predictions(
        '```json\n[{"id":"e1","s":"support","t":"third_party","c":0.91},{"id":"e2","s":"oppose","t":"parent","c":0.85}]\n```'
    )
    assert len(parsed) == 2
    assert parsed[0]["stance"] == "support" and parsed[0]["target_of_profanity"] == "third_party"
    assert parsed[1]["stance"] == "oppose" and parsed[1]["s_uv"] < -0.7


def test_eval_vn_teacher_pilot_passes_root_texts_for_include_root_adapter(tmp_path: Path) -> None:
    pair_csv = tmp_path / "pairs.csv"
    with pair_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "edge_id",
                "cascade_id",
                "topic_id",
                "root_text",
                "parent_text",
                "reply_text",
                "gold_adjudicated_stance",
                "gold_adjudicated_hostility",
                "sampling_weight",
            ],
        )
        w.writeheader()
        for idx, (st, ho) in enumerate([("support", "clean"), ("oppose", "uncivil"), ("neutral", "clean")], start=1):
            w.writerow(
                {
                    "edge_id": f"e{idx}",
                    "cascade_id": "c1",
                    "topic_id": "t1",
                    "root_text": f"Root headline {idx}",
                    "parent_text": f"Parent comment {idx}",
                    "reply_text": f"Reply body {idx}",
                    "gold_adjudicated_stance": st,
                    "gold_adjudicated_hostility": ho,
                    "sampling_weight": "1.0",
                }
            )

    captured: list[list[str] | None] = []

    class _RootAwareDummyScorer:
        include_root = True

        def score_pairs(self, parent_texts, reply_texts, *, root_texts=None, **_kwargs):
            captured.append(list(root_texts) if root_texts is not None else None)
            n = len(reply_texts)
            return {
                "s_uv": np.asarray([0.8, -0.8, 0.0][:n], dtype=np.float32),
                "stance_probs": np.asarray(
                    [[0.85, 0.10, 0.05], [0.05, 0.10, 0.85], [0.10, 0.80, 0.10]][:n],
                    dtype=np.float32,
                ),
                "pred_label": ["support", "oppose", "neutral"][:n],
            }

    res = evaluate_vn_teacher_pilot(
        scorer=_RootAwareDummyScorer(),
        backend="dummy_include_root",
        pair_csvs=(pair_csv,),
        eval_trees=False,
    )
    assert captured == [["Root headline 1", "Root headline 2", "Root headline 3"]]
    assert res["pair_metrics_140"]["accuracy"] == pytest.approx(1.0)


def test_dual_ce_student_adapter_applies_neutral_logit_bias_and_root_texts() -> None:
    from scripts.frontier_teacher_pipeline import DualCEStudentScorerAdapter

    class _ListTok:
        pad_token_id = 1
        cls_token_id = 0
        sep_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            tokens = [10 + (len(w) % 20) for w in str(text).split()]
            return tokens or [11]

        def __call__(self, text_a: str, text_b: str | None = None, add_special_tokens: bool = True, **_kwargs):
            ids = self.encode(text_a, add_special_tokens=False)
            if text_b is not None:
                ids = ids + ([2, 2] if add_special_tokens else []) + self.encode(text_b, add_special_tokens=False)
            if add_special_tokens:
                ids = [0] + ids + [2]
            return {"input_ids": ids}

    class _StubEncoder:
        config = SimpleNamespace(model_type="xlm-roberta", max_position_embeddings=514, pad_token_id=1)

    class _StubModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _StubEncoder()
            self.seen_lengths: list[int] = []

        def forward(self, input_ids, **_kwargs):
            self.seen_lengths.append(int(input_ids.shape[1]))
            bsz = int(input_ids.shape[0])
            logits = torch.tensor([[1.0, 1.5, -2.0]] * bsz, dtype=torch.float32)
            probs = torch.softmax(logits, dim=-1)
            return {
                "stance_logits": logits,
                "stance_probs": probs,
                "s_uv": (probs[:, 0] - probs[:, 2]),
                "h_uv": torch.zeros((bsz,), dtype=torch.float32),
            }

    stub_model = _StubModel()
    adapter = DualCEStudentScorerAdapter.__new__(DualCEStudentScorerAdapter)
    adapter.device = torch.device("cpu")
    adapter.model = stub_model
    adapter.tok = _ListTok()
    adapter.meta = {"include_root_context": True, "neutral_logit_bias": -1.0}
    adapter.include_root = True
    adapter.neutral_logit_bias = -1.0

    # Without bias (0.0), logit 1 (neutral=1.5) wins; with bias=-1.0 (neutral=0.5), logit 0 (support=1.0) wins.
    out_with_root = adapter.score_pairs(["Parent"], ["Reply"], root_texts=["Unique headline context words"])
    out_no_root = adapter.score_pairs(["Parent"], ["Reply"], root_texts=None)
    assert out_with_root["pred_label"] == ["support"]
    assert float(out_with_root["s_uv"][0]) > 0.5
    assert stub_model.seen_lengths[0] > stub_model.seen_lengths[1]


def test_build_vn_v2_feature_bank_preserves_src_and_writes_bfs_root_stance(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    import pyarrow as pa
    from scripts.build_vn_v2_features import build_vn_v2_feature_bank
    from src.data.schema import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA, save_cascade_parquet

    src_dir = tmp_path / "vn_v1"
    dst_dir = tmp_path / "vn_v2"
    ts0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    ts1 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
    ts2 = datetime(2026, 1, 1, 0, 10, tzinfo=timezone.utc)
    nodes_tbl = pa.Table.from_pylist(
        [
            {"node_id": "r1", "cascade_id": "c1", "topic_id": "t1", "parent_id": None, "user_id_hash": "u0", "created_at_utc": ts0, "text": "Root post", "is_root": True, "lang": "vi", "source_dataset": "test_v2", "rumor_label": None},
            {"node_id": "c1_1", "cascade_id": "c1", "topic_id": "t1", "parent_id": "r1", "user_id_hash": "u1", "created_at_utc": ts1, "text": "Oppose root", "is_root": False, "lang": "vi", "source_dataset": "test_v2", "rumor_label": None},
            {"node_id": "c1_2", "cascade_id": "c1", "topic_id": "t1", "parent_id": "c1_1", "user_id_hash": "u2", "created_at_utc": ts2, "text": "Support parent oppose", "is_root": False, "lang": "vi", "source_dataset": "test_v2", "rumor_label": None},
        ],
        schema=NODES_ARROW_SCHEMA,
    )
    edges_tbl = pa.Table.from_pylist(
        [
            {"edge_id": "e1", "cascade_id": "c1", "source_id": "r1", "target_id": "c1_1", "created_at_utc": ts1, "time_delay_sec": 300.0, "edge_type": "reply"},
            {"edge_id": "e2", "cascade_id": "c1", "source_id": "c1_1", "target_id": "c1_2", "created_at_utc": ts2, "time_delay_sec": 300.0, "edge_type": "reply"},
        ],
        schema=EDGES_ARROW_SCHEMA,
    )
    save_cascade_parquet(nodes_tbl, edges_tbl, output_dir=src_dir, validate=True)
    (src_dir / "topic_splits.json").write_text(json.dumps({"train": ["t1"], "val": [], "test": []}), encoding="utf-8")

    orig_emb = torch.randn((3, 768), dtype=torch.float32)
    orig_ea = torch.zeros((2, 2), dtype=torch.float32)
    torch.save(
        {
            "dataset": "vn",
            "lang": "vi",
            "edge_dim": 2,
            "node_embeddings": orig_emb,
            "node_id_to_idx": {"r1": 0, "c1_1": 1, "c1_2": 2},
            "edge_attr": orig_ea,
            "edge_id_to_idx": {"e1": 0, "e2": 1},
        },
        src_dir / "nlp_features.pt",
    )

    class _Tok:
        pad_token_id = 1
        cls_token_id = 0
        sep_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (len(w) % 10) for w in str(text).split()] or [11]

        def __call__(self, text_a: str, text_b: str | None = None, add_special_tokens: bool = True, **_kwargs):
            ids = self.encode(text_a, False) + ([2, 2] + self.encode(text_b, False) if text_b is not None else [])
            return {"input_ids": ([0] + ids + [2]) if add_special_tokens else ids}

    class _StubModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = SimpleNamespace(config=SimpleNamespace(model_type="xlm-roberta", max_position_embeddings=514, pad_token_id=1))

        def forward(self, input_ids, **_kwargs):
            bsz = int(input_ids.shape[0])
            # Batch length sorted: shorter e1 ("Oppose root") vs longer e2 ("Support parent oppose")
            logits = torch.tensor([[-3.0, -1.0, 3.0], [3.0, -1.0, -3.0]][:bsz], dtype=torch.float32)
            probs = torch.softmax(logits, dim=-1)
            return {"stance_logits": logits, "stance_probs": probs, "s_uv": probs[:, 0] - probs[:, 2], "h_uv": torch.full((bsz,), 0.25)}

    summary = build_vn_v2_feature_bank(
        src_dir=src_dir,
        dst_dir=dst_dir,
        ce_dir=tmp_path / "dummy_ce",
        batch_size=8,
        scorer_bundle=(_StubModel(), _Tok(), {"include_root_context": True, "neutral_logit_bias": 0.0}),
    )
    assert summary["num_edges"] == 2
    assert (dst_dir / "topic_splits.json").is_file()
    v2_feats = torch.load(dst_dir / "nlp_features.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(v2_feats["node_embeddings"], orig_emb)
    assert v2_feats["edge_pred_label"]["e1"] == "oppose"
    assert v2_feats["edge_pred_label"]["e2"] == "support"
    # e1 opposes root -> c1_1 root stance < 0; e2 supports c1_1 -> c1_2 also root-aligned < 0!
    assert v2_feats["node_root_stance"]["c1_1"] < -0.5
    assert v2_feats["node_root_stance"]["c1_2"] < -0.5
    assert v2_feats["teacher_edge_stance"] == v2_feats["edge_stance"]
    # Source untouched
    v1_feats = torch.load(src_dir / "nlp_features.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(v1_feats["edge_attr"], orig_ea)



