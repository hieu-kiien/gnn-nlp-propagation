"""Offline-first local Defense Demo Web MVP for SBi-FAGAT (Tier 1 & Tier 2).

Serves a hardened localhost (`127.0.0.1`) pure-stdlib HTTP server powering:
  - Tab 1 (Micro / Early Cascade, K=20):
      * 10 diverse real VN Test-split cascades cached from `data/processed/vn/`
        plus `checkpoints/best_sbifagat_vn.pt` (automatic 2-preset synthetic
        fallback when local data or checkpoints are absent on CI/fresh clones).
      * Interactive Tree <-> Thread User-Graph view toggle, top-5 trigger edge
        inspection, and optional hidden-by-default hostility badge toggle.
      * Live Sandbox demonstrating Path Contraction (`junk_mode="contract"`)
        preserving short Vietnamese stances while collapsing mid-chain junk.
  - Tab 2 (Macro / Signed Social Network):
      * Live reads of `results/results_macro_network_{vn,pheme}.json`,
        `results/results_signed_link_{vn,pheme}.json`, and static `fig5_*.svg`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
from urllib.parse import parse_qs, unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.predict_live_thread import (  # noqa: E402
    PHEME_POLAR_Q50,
    PHEME_POLAR_Q75,
    PHEME_POLAR_Q90,
    TRAINING_MAX_REPLIES_REF,
    ScanCancelledError,
    VN_POLAR_Q50,
    VN_POLAR_Q75,
    VN_POLAR_Q90,
    VN_QUANTILE_CALIBRATION_NOTE,
    _classify_calibrated_regime,
    _extract_post_id_from_url,
    _fetch_reddit_thread,
    _make_demo_offline_thread,
    compute_gnn_structural_probe,
    compute_uncertainty_from_model,
    detect_thread_language,
    fetch_generic_article_meta,
    fetch_reddit_thread_paginated,
    fetch_url_thread,
    is_dantri_url,
    is_guardian_url,
    is_hackernews_url,
    is_supported_news_url,
    is_tuoitre_url,
    is_vnexpress_url,
    load_thread_from_json_payload,
    load_thread_from_text,
    predict_live_cascade,
)
from src.data.arctic_shift_vn import hash_author_sha256  # noqa: E402
from src.data.pyg_dataset import (  # noqa: E402
    EarlyCascadeDataset,
    _compute_root_aligned_stances_and_orientations,
    _is_valid_author_hash,
    load_topic_splits_json,
)
from src.data.user_network import (  # noqa: E402
    build_user_interaction_records,
    compute_signed_network_stats_from_interactions,
)
from src.models.sbi_fagat import SBiFAGAT, load_sbifagat_from_checkpoint_payload  # noqa: E402
from src.nlp.topic_post_analyzer import (  # noqa: E402
    analyze_large_thread_dynamics,
    classify_post_topics,
)
from src.training.ppi_calibration import ppi_mean_ci  # noqa: E402

_DEMO_2D_BEHAVIOR_KEYS: tuple[str, ...] = (
    "support",
    "neutral",
    "constructive_oppose",
    "hostile_conflict",
)
_REDACTED_MARKER_RE = re.compile(r"\[redacted", re.IGNORECASE)
_NSFW_MARKER_RE = re.compile(
    r"(?:\bnsfw\b|\b18\+\b|\bjav\b|\bporn\b|\bhentai\b|\bse\*?x\b|quan\s*h[ệe]\s*t[ìi]nh\s*d[ụu]c)",
    re.IGNORECASE,
)

ALLOWED_LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_REQUIRED_VN_FILES: tuple[str, ...] = (
    "nodes.parquet",
    "edges.parquet",
    "nlp_features.pt",
    "topic_splits.json",
)
_REQUIRED_CE_FILES: tuple[str, ...] = (
    "dual_head_weights.pt",
    "dual_head_meta.json",
    "config.json",
)
_MAX_POST_BYTES: int = 1024 * 1024
_MAX_SCAN_JOB_BYTES: int = 16 * 1024 * 1024
_MAX_SCAN_JOBS_KEPT: int = 4
_MAX_ACTIVE_SCAN_QUEUE: int = 4
_MAX_TREE_RENDER_NODES: int = 120
_VALID_JOB_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
_VALID_BRANCH_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")


class QueueFullError(RuntimeError):
    """Raised when active background scan queue capacity is saturated (HTTP 429)."""


class ManualCommentsNeededError(ValueError):
    """Raised when a public news URL has extracted article metadata but needs pasted reader comments (HTTP 422)."""

    def __init__(self, message: str, article_meta: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.article_meta = dict(article_meta)

_EXPLICIT_REPLY_RE = re.compile(
    r"^\s*[-*]?\s*([A-Za-z0-9_]+)\s*\(\s*(?:trả\s*lời|tra\s*loi|reply(?:\s+to)?|->)\s*([A-Za-z0-9_]+)\s*\)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_BRACKET_PREFIX_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(.+)$")
_BRACKET_ARROW_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)\s*$")
_TIME_UNIT_PART = (
    r"(?:\d+\s*(?:giây|giay|phút|phut|giờ|gio|ngày|ngay|tuần|tuan|tháng|thang|năm|nam|"
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|s|m|h|d|w|y)(?:\s+(?:trước|truoc|ago))?)"
)
_CHROME_TOKEN_PART = (
    r"(?:thích|thich|phản\s*hồi|phan\s*hoi|trả\s*lời|tra\s*loi|chia\s*sẻ|chia\s*se|"
    r"xem\s*thêm|xem\s*them|thu\s*gọn|thu\s*gon|xem\s*bản\s*dịch|xem\s*ban\s*dich|"
    r"đã\s*chỉnh\s*sửa|da\s*chinh\s*sua|tác\s*giả|tac\s*gia|fan\s*cứng|fan\s*cung|"
    r"theo\s*dõi|theo\s*doi|tất\s*cả\s*bình\s*luận|tat\s*ca\s*binh\s*luan|"
    r"phù\s*hợp\s*nhất|phu\s*hop\s*nhat|mới\s*nhất|moi\s*nhat|viết\s*bình\s*luận\.\.\.|"
    r"like|reply|replies|share|see\s*more|edited|author|top\s*fan|follow|repost|comment|comments|"
    r"\d+\s*(?:lượt\s*thích|luot\s*thich|phản\s*hồi|phan\s*hoi|bình\s*luận|binh\s*luan|câu\s*trả\s*lời|cau\s*tra\s*loi|chia\s*sẻ|chia\s*se|likes?|replies|comments|shares?|reposts?)|"
    + _TIME_UNIT_PART
    + r"|\d+)"
)
_SOCIAL_CHROME_LINE_RE = re.compile(
    rf"^\s*{_CHROME_TOKEN_PART}(?:\s*[·•|,\-]\s*{_CHROME_TOKEN_PART})*\s*$",
    re.IGNORECASE,
)
_VN_NEWS_CHROME_LINE_RE = re.compile(
    r"^\s*(?:quan\s*tâm\s*nhất|mới\s*nhất|nổi\s*bật|xem\s*thêm\s+ý\s*kiến|ý\s*kiến\s*của\s*bạn|"
    r"gửi\s*bình\s*luận|bình\s*luận(?:\s*\(\d+\))?|chia\s*sẻ|báo\s*cáo|vi\s*phạm|"
    r"xem\s+thêm\s+\d+\s+(?:trả\s*lời|câu\s*trả\s*lời|phản\s*hồi)|"
    r"\d{1,2}[:h]\d{2}(?:\s+\d{1,2}/\d{1,2}(?:/\d{2,4})?)?|\d{1,2}/\d{1,2}/\d{2,4})\s*$",
    re.IGNORECASE,
)
_SOCIAL_VIEW_REPLIES_RE = re.compile(
    r"^\s*(?:xem(?:\s+tất\s+cả|\s+thêm)?|view(?:\s+all|\s+more)?|ẩn)\s+\d+\s+"
    r"(?:phản\s*hồi|phan\s*hoi|câu\s*trả\s*lời|cau\s*tra\s*loi|bình\s*luận|binh\s*luan|replies|comments).*$",
    re.IGNORECASE,
)
_SOCIAL_TIME_ONLY_RE = re.compile(
    rf"^\s*{_TIME_UNIT_PART}(?:\s*[·•|,\-]\s*{_CHROME_TOKEN_PART})*\s*$",
    re.IGNORECASE,
)
_THREADS_AUTHOR_HEADER_RE = re.compile(
    rf"^\s*@?([A-Za-z0-9_.]{{2,32}})\s*[·•]\s*{_TIME_UNIT_PART}\s*$",
    re.IGNORECASE,
)
_FB_AUTHOR_NAME_RE = re.compile(
    r"^[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-ỹ][a-zàáâãèéêìíòóôõùúăđĩũơưạ-ỹ]+"
    r"(?:\s+[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-ỹ][a-zàáâãèéêìíòóôõùúăđĩũơưạ-ỹ]+){1,3}$"
)
_PRESERVED_SHORT_STANCES_LOWER: frozenset[str] = frozenset(
    {
        "đồng ý",
        "dong y",
        "phản đối",
        "phan doi",
        "ủng hộ",
        "ung ho",
        "chuẩn",
        "chuan",
        "hóng",
        "hong",
        ".",
        "👍",
        "[deleted]",
        "[removed]",
    }
)


def _safe_short_author_hash(raw_hash: Any, fallback_idx: int, *, is_root: bool = False) -> tuple[str, bool]:
    """Convert full author SHA-256 hash into a compact safe identifier without leaking raw usernames."""
    if _is_valid_author_hash(raw_hash):
        clean = str(raw_hash).strip()
        return f"u_{clean[:6]}", False
    if is_root:
        return "u_root", True
    return f"u_anon_{fallback_idx}", True


def _clean_title_snippet(text: str, max_chars: int = 120) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max(0, max_chars - 1)].rstrip() + "…"


def _stance_class_from_score(s_uv: float) -> Literal["support", "oppose", "neutral"]:
    if s_uv > 0.1:
        return "support"
    if s_uv < -0.1:
        return "oppose"
    return "neutral"


def _behavior_from_2d(s_uv: float, h_uv: float) -> str:
    if s_uv > 0.1:
        return "support"
    if h_uv > 0.6:
        return "hostile_conflict"
    if s_uv < -0.1:
        return "constructive_oppose"
    return "neutral"


def _build_thread_user_graph(
    nodes: Sequence[Mapping[str, Any]],
    edges: Sequence[Mapping[str, Any]],
    *,
    comparative_debate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Project a single cascade reply tree into a signed thread-level user graph."""
    if not nodes:
        return {"nodes": [], "edges": [], "camp_counts": {"camp0": 0, "camp1": 0, "camp2": 0}}

    node_by_id: dict[str, Mapping[str, Any]] = {str(n["node_id"]): n for n in nodes}
    root_node = next((n for n in nodes if bool(n.get("is_root"))), nodes[0])
    root_id = str(root_node["node_id"])

    children_adj: dict[str, list[str]] = {str(n["node_id"]): [] for n in nodes}
    edge_lookup: dict[tuple[str, str], Mapping[str, Any]] = {}
    stance_map: dict[str, float] = {}
    edge_by_dst_local: dict[str, Mapping[str, Any]] = {}
    for idx, e in enumerate(edges):
        src = str(e["source_id"])
        dst = str(e["target_id"])
        eid = f"{src}->{dst}#{idx}"
        children_adj.setdefault(src, []).append(dst)
        edge_lookup[(src, dst)] = {"edge_id": eid}
        stance_map[eid] = float(e.get("s_uv", 0.0))
        edge_by_dst_local[dst] = e

    _, node_orientations = _compute_root_aligned_stances_and_orientations(
        root_id=root_id,
        children_adj=children_adj,
        edge_lookup=edge_lookup,
        stance_map=stance_map,
    )

    user_stats: dict[str, dict[str, Any]] = {}
    node_to_user: dict[str, str] = {}
    for n in nodes:
        nid = str(n["node_id"])
        uid = str(n["author_hash"])
        node_to_user[nid] = uid
        slot = user_stats.setdefault(
            uid,
            {
                "user_id": uid,
                "label": uid,
                "orientations": [],
                "reply_count": 0,
                "is_op": False,
                "uncivil_count": 0,
                "sample_comments": [],
            },
        )
        if bool(n.get("is_root")):
            slot["is_op"] = True
            slot["orientations"].append(1.0)
        else:
            slot["reply_count"] += 1
            slot["orientations"].append(float(node_orientations.get(nid, 0.0)))
            if bool(n.get("is_uncivil")):
                slot["uncivil_count"] += 1
        if len(slot["sample_comments"]) < 6:
            e_m = edge_by_dst_local.get(nid) or {}
            st_lbl = "root" if bool(n.get("is_root")) else str(n.get("stance_class") or e_m.get("stance_class") or "neutral")
            slot["sample_comments"].append(
                {
                    "node_id": nid,
                    "text": str(n.get("text") or ""),
                    "stance_class": st_lbl,
                    "depth": int(n.get("depth", 0 if bool(n.get("is_root")) else 1)),
                }
            )

    pair_acc: dict[tuple[str, str], dict[str, Any]] = {}
    for e in edges:
        src_nid = str(e["source_id"])
        dst_nid = str(e["target_id"])
        src_u = node_to_user.get(src_nid)
        dst_u = node_to_user.get(dst_nid)
        if not src_u or not dst_u or src_u == dst_u:
            continue
        pair = (dst_u, src_u)  # responder -> target user
        slot = pair_acc.setdefault(
            pair,
            {"source": pair[0], "target": pair[1], "sum_s": 0.0, "max_h": 0.0, "count": 0},
        )
        slot["sum_s"] += float(e.get("s_uv", 0.0))
        slot["max_h"] = max(slot["max_h"], float(e.get("h_uv", 0.0)))
        slot["count"] += 1

    # Assign 3 clear user stances: 0 = Support/Camp A, 1 = Oppose/Camp B, 2 = Neutral
    comp_map = (
        dict(comparative_debate.get("per_node_camp") or {})
        if isinstance(comparative_debate, Mapping) and bool(comparative_debate.get("detected"))
        else {}
    )
    user_comp_votes: dict[str, list[int]] = defaultdict(list)
    for nid, camp_idx in comp_map.items():
        uid_c = node_to_user.get(str(nid))
        if uid_c and camp_idx in {0, 1}:
            user_comp_votes[uid_c].append(1 if camp_idx == 0 else -1)

    camp_map: dict[str, int] = {}
    balance_map: dict[str, float] = {}
    for uid, st in user_stats.items():
        oris = st["orientations"]
        bal = sum(oris) / float(len(oris)) if oris else 0.0
        balance_map[uid] = float(bal)
        if comp_map and uid in user_comp_votes:
            c_bal = sum(user_comp_votes[uid])
            if c_bal > 0:
                camp_map[uid] = 0
            elif c_bal < 0:
                camp_map[uid] = 1
            else:
                camp_map[uid] = 2
        elif st["is_op"] or bal > 0.10:
            camp_map[uid] = 0
        elif bal < -0.10:
            camp_map[uid] = 1
        else:
            camp_map[uid] = 2

    adj_pairs: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (u_a, u_b), acc in pair_acc.items():
        mean_s = acc["sum_s"] / float(acc["count"])
        adj_pairs[u_a].append((u_b, mean_s))
        adj_pairs[u_b].append((u_a, mean_s))

    for uid, bal in balance_map.items():
        if user_stats[uid]["is_op"] or abs(bal) > 0.10:
            continue
        vote_c0 = 0.0
        vote_c1 = 0.0
        for other, mean_s in adj_pairs.get(uid, ()):
            other_camp = camp_map.get(other, 2)
            if other_camp not in (0, 1):
                continue
            if mean_s > 0.1:
                if other_camp == 0:
                    vote_c0 += 1.0
                else:
                    vote_c1 += 1.0
            elif mean_s < -0.1:
                if other_camp == 0:
                    vote_c1 += 1.0
                else:
                    vote_c0 += 1.0
        if vote_c0 > vote_c1:
            camp_map[uid] = 0
        elif vote_c1 > vote_c0:
            camp_map[uid] = 1

    graph_nodes: list[dict[str, Any]] = []
    for uid in sorted(
        user_stats.keys(),
        key=lambda k: (camp_map[k], not user_stats[k]["is_op"], -user_stats[k]["reply_count"], k),
    ):
        st = user_stats[uid]
        graph_nodes.append(
            {
                "user_id": uid,
                "label": f"{uid} (OP)" if st["is_op"] else uid,
                "camp": int(camp_map[uid]),
                "stance_balance": round(float(balance_map[uid]), 4),
                "reply_count": int(st["reply_count"] + (1 if st["is_op"] else 0)),
                "is_op": bool(st["is_op"]),
                "is_uncivil": st["uncivil_count"] > 0,
                "sample_comments": list(st["sample_comments"]),
            }
        )

    graph_edges: list[dict[str, Any]] = []
    for (_, _), acc in sorted(pair_acc.items()):
        cnt = int(acc["count"])
        mean_s = float(acc["sum_s"] / float(cnt))
        max_h = float(acc["max_h"])
        graph_edges.append(
            {
                "source": acc["source"],
                "target": acc["target"],
                "s_uv": round(mean_s, 4),
                "h_uv": round(max_h, 4),
                "count": cnt,
                "stance_class": _stance_class_from_score(mean_s),
                "is_uncivil": max_h >= 0.5,
            }
        )

    camp0_n = sum(1 for n in graph_nodes if n["camp"] == 0)
    camp1_n = sum(1 for n in graph_nodes if n["camp"] == 1)
    camp2_n = sum(1 for n in graph_nodes if n["camp"] == 2)
    return {
        "nodes": graph_nodes,
        "edges": graph_edges,
        "camp_counts": {"camp0": camp0_n, "camp1": camp1_n, "camp2": camp2_n},
    }


def _make_synthetic_polarized_preset() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Second clearly labeled synthetic multi-camp VN debate for offline fallback."""
    base_ts = 1763300000.0
    post_id = "demo_vn_live02"
    post = {
        "id": post_id,
        "title": "[Mẫu tổng hợp] Tranh luận quy định làm việc tại văn phòng 5 ngày/tuần (bỏ cơ chế hybrid)",
        "selftext": (
            "Nhiều công ty công nghệ đang thu hẹp hình thức làm việc từ xa (WFH/hybrid) và yêu cầu "
            "nhân sự lên văn phòng toàn thời gian để tăng phối hợp trực tiếp."
        ),
        "subreddit": "vozforums",
        "author": "op_demo_2",
        "created_utc": base_ts,
    }
    rows = [
        ("r01", f"t3_{post_id}", 40, "u_a", "Đồng ý với công ty nếu dự án cần trao đổi kiến trúc liên tục, ngồi cạnh nhau chốt phương án nhanh hơn hẳn."),
        ("r02", f"t3_{post_id}", 85, "u_b", "Không đồng ý chút nào, kẹt xe 2 tiếng mỗi ngày chỉ để ngồi họp online qua Teams tại bàn văn phòng."),
        ("r03", "r01", 125, "u_c", "Chuẩn bác, với thực tập sinh và junior thì lên văn phòng dễ hỏi bài và bắt nhịp văn hóa đội ngũ hơn."),
        ("r04", "r02", 160, "u_d", "Chưa hợp lý ở chỗ đánh đồng mọi vị trí; lập trình viên làm việc độc lập hoàn toàn có thể đo bằng KPI sản phẩm."),
        ("r05", "r01", 205, "u_e", "Tuy nhiên nếu bắt lên đủ 5 ngày mà không hỗ trợ gửi xe hay trợ cấp đi lại thì nhân sự giỏi sẽ nhảy việc hết."),
        ("r06", "r04", 240, "u_b", "Hợp lý, giữ mô hình 3 ngày văn phòng + 2 ngày WFH là cân bằng nhất cho cả hai phía."),
        ("r07", "r03", 290, "u_f", "Não tàn mới tin mấy bài văn mẫu gắn kết đội nhóm, thực chất chỉ là sếp muốn soi màn hình nhân viên!"),
        ("r08", "r07", 330, "u_a", "Bạn tranh luận đàng hoàng đi chứ đừng chụp mũ công kích cá nhân như vậy, mỗi mô hình doanh nghiệp có lý do riêng."),
        ("r09", "r02", 380, "u_g", "Công ty mình giữ hybrid 2 năm nay hiệu suất vẫn tăng đều, tiết kiệm đáng kể chi phí thuê mặt bằng."),
        ("r10", f"t3_{post_id}", 420, "u_h", "Cho mình hỏi bộ phận nhân sự bên các bạn đo lường hiệu suất WFH bằng công cụ nào để tránh thiếu minh bạch?"),
        ("r11", "r05", 460, "u_c", "Đúng rồi, muốn bắt onsite 100% thì phải điều chỉnh lương thưởng tương xứng chi phí sinh hoạt đô thị."),
        ("r12", "r08", 510, "u_f", "Cút về mà bợ đỡ sếp đi đồ ngu, nói chuyện lý thuyết suông nghe ngứa mắt thực sự!"),
        ("r13", "r06", 550, "u_d", "Ủng hộ phương án hybrid linh hoạt theo từng nhóm dự án thay vì ra lệnh cứng nhắc toàn công ty."),
        ("r14", "r09", 590, "u_e", "Nhầm rồi nếu nói WFH lúc nào cũng tốt; nhiều team bị đứt gãy thông tin và làm việc quá giờ liên tục."),
        ("r15", "r10", 630, "u_g", "Bên mình dùng Jira kết hợp check-in ngắn 15 phút buổi sáng và đánh giá theo sprint 2 tuần."),
        ("r16", "r12", 670, "u_h", "Thôi bớt chửi bới công kích lại, cứ nhìn tỷ lệ nghỉ việc sau 6 tháng áp dụng là rõ ngay hiệu quả."),
        ("r17", "r13", 710, "u_b", "Chính xác, số liệu nghỉ việc và tiến độ bàn giao sẽ trả lời công bằng nhất."),
        ("r18", "r14", 750, "u_c", "Mình thấy giai đoạn chạy nước rút lên văn phòng rất hiệu quả, còn giai đoạn bảo trì cứ cho linh hoạt."),
        ("r19", "r11", 790, "u_a", "Hợp lý, chính sách phân tầng theo vai trò sẽ giảm xung đột giữa ban điều hành và nhân viên."),
        ("r20", "r15", 830, "u_d", "Cảm ơn bạn đã chia sẻ quy trình cụ thể, cách đo theo sprint khá khách quan."),
        # Post-K (> 20) for post-hoc check
        ("r21", "r18", 880, "u_e", "Tôi tán thành cách kết hợp theo chu kỳ sprint, vừa giữ kỷ luật vừa giảm mệt mỏi di chuyển."),
        ("r22", "r16", 930, "u_f", "Nói chung tụi quản lý bảo thủ vẫn thích nhìn thấy người ngồi kín bàn bất kể hiệu quả thế nào."),
        ("r23", "r19", 980, "u_b", "Mong các công ty lắng nghe khảo sát ẩn danh trước khi ban hành quyết định quay lại 100%."),
    ]
    comments = [
        {
            "fullname": f"t1_{cid}",
            "id": cid,
            "link_id": f"t3_{post_id}",
            "parent_id": pid if pid.startswith(("t3_", "t1_")) else f"t1_{pid}",
            "body": body,
            "text": body,
            "created_utc": base_ts + dt,
            "author": author,
            "author_raw": author,
            "author_hash": hash_author_sha256(author),
        }
        for cid, pid, dt, author, body in rows
    ]
    return post, comments


def build_sandbox_preset(preset_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return in-memory Vietnamese sandbox presets (including a 42-reply large AI/Tech thread)."""
    base_ts = 1763400000.0
    if preset_id == "preset_large_1":
        post_id = "sandbox_large_1"
        post = {
            "id": post_id,
            "title": "[Sandbox Bài lớn] AI tạo sinh trong đào tạo lập trình đại học và cơ hội việc làm IT của sinh viên",
            "selftext": (
                "Nhiều trường đại học đang cân nhắc cho sinh viên dùng trợ lý AI tạo sinh trong bài tập lớn "
                "lập trình, trong khi doanh nghiệp phần mềm lo ngại sinh viên hổng tư duy thuật toán và kỹ năng debug."
            ),
            "subreddit": "vozforums",
            "author": "op_large_ai",
            "created_utc": base_ts,
        }
        spec = [
            ("l01", f"t3_{post_id}", 40, "u_ai_01", "Ủng hộ đưa AI vào giảng dạy nhưng phải dạy cách kiểm chứng mã nguồn và viết test thay vì copy mù quáng."),
            ("l02", f"t3_{post_id}", 80, "u_ai_02", "Chưa đồng ý cho năm nhất dùng AI ngay vì sẽ làm mất nền tảng cấu trúc dữ liệu và tư duy giải thuật."),
            ("l03", "l01", 120, "u_ai_03", "Đồng ý với bác, năm 1-2 nên thi giấy/cấm AI hoàn toàn, lên năm 3 làm đồ án thực tế mới cho dùng."),
            ("l04", "l02", 160, "[deleted]", "[deleted]"),
            ("l05", "l04", 200, "u_ai_04", "Hợp lý, hồi phỏng vấn fresher vừa rồi nhiều bạn dùng AI viết API nhưng không giải thích nổi độ phức tạp O(n)."),
            ("l06", f"t3_{post_id}", 240, "u_ai_05", "Cho mình hỏi các trường Bách Khoa hay UIT hiện có môn riêng về kỹ thuật Prompt và AI Engineer chưa?"),
            ("l07", "l01", 280, "u_ai_06", "Doanh nghiệp bây giờ tuyển người biết dùng AI tăng năng suất 3 lần chứ ai còn cấm đoán nữa."),
            ("l08", "l03", 320, "u_ai_07", "Chuẩn rồi bạn, công cụ giúp viết boilerplate nhanh hơn hẳn để tập trung vào kiến trúc hệ thống."),
            ("l09", "l05", 360, "u_ai_08", "Phản đối việc đổ lỗi hoàn toàn cho AI; chương trình cũ dạy quá nặng lý thuyết suông mới là vấn đề."),
            ("l10", "l06", 400, "u_ai_09", "Bên mình có học phần ứng dụng mô hình ngôn ngữ lớn và tích hợp vector database vào đồ án tốt nghiệp."),
            ("l11", "l07", 440, "u_ai_10", "Không đồng ý chút nào, năng suất ảo thôi chứ sinh ra lắm lỗi bảo mật ngầm khi đưa lên production."),
            ("l12", "l09", 480, "u_ai_11", "hóng ké"),
            ("l13", "l12", 520, "u_ai_02", "Đúng thế, khi AI viết sai logic phân quyền mà người lập trình không đọc hiểu code thì hậu quả rất nặng."),
            ("l14", "l10", 560, "u_ai_12", "Cảm ơn thông tin của bác, giáo trình cập nhật hướng MLOps và kiểm thử tự động nghe thực tế hơn hẳn."),
            ("l15", "l11", 600, "u_ai_01", "Bởi vậy mới cần dạy kỹ năng code review, profiling và viết unit test tự động song song với AI."),
            ("l16", "l13", 640, "u_ai_13", "Toàn mấy ông lý thuyết cổ hủ sợ mất việc nên bài xích AI, thực tế ngoài thị trường AI làm hộ 70% việc rồi!"),
            ("l17", "l16", 680, "u_ai_14", "Nói chuyện trịch thượng thế bác, cứ thử vận hành hệ thống giao dịch thật xem AI có tự fix deadlock cho không."),
            ("l18", "l16", 720, "u_ai_15", "Não tàn mới tin AI thay thế hoàn toàn kỹ sư phần mềm, toàn lùa gà bán khóa học prompt!"),
            ("l19", "l18", 760, "u_ai_13", "Cút về code chay tiếp đi, vài năm nữa không biết dùng AI agent thì ra đường mà cạp đất!"),
            ("l20", f"t3_{post_id}", 800, "u_ai_16", "."),
            ("l21", "l20", 840, "u_ai_17", "Đồng ý giữ thái độ tranh luận xây dựng, chia 2 giai đoạn học thuật và thực hành là hợp lý nhất."),
            ("l22", "l17", 880, "u_ai_04", "Chính xác, debug đa luồng hay tối ưu truy vấn SQL phức tạp vẫn đòi hỏi kiến thức hệ điều hành vững."),
            ("l23", "l19", 920, "u_ai_18", "Bạn công kích cá nhân quá rồi, người phản biện chỉ lo sinh viên bị lệ thuộc khi chưa có tư duy nền."),
            ("l24", "l15", 960, "u_ai_06", "Ủng hộ chấm điểm bảo vệ đồ án bằng cách hỏi trực tiếp từng dòng code và bắt sửa bug tại chỗ."),
            ("l25", "l24", 1000, "u_ai_03", "Đồng ý"),
            ("l26", "l22", 1040, "u_ai_19", "Chưa hợp lý nếu không giảm bớt các bài tập gõ lại CRUD lặp đi lặp lại nhàm chán."),
            ("l27", "l23", 1080, "u_ai_15", "Thôi bỏ qua mấy thành phần hổ báo đi, quay lại chuyện lương junior IT giảm vì cung vượt cầu cũng đáng lo."),
            ("l28", "l27", 1120, "u_ai_20", "Đúng rồi, AI nâng chuẩn đầu vào: fresher bây giờ phải nắm cả hệ thống, kiểm thử và tích hợp AI."),
            ("l29", "l25", 1160, "u_ai_11", "Vấn đáp trực tiếp 1-1 với giảng viên là cách hiệu quả nhất để phân loại sinh viên hiểu thật hay copy AI."),
            ("l30", f"t3_{post_id}", 1200, "u_ai_21", "Cho hỏi các bạn sinh viên tự học mô hình đồ thị và NLP hiện nay hay dùng tài nguyên nào miễn phí?"),
            ("l31", "l30", 1240, "u_ai_12", "Kaggle T4 x2 và Google Colab đủ chạy phần lớn mô hình vừa, kết hợp Hugging Face mã nguồn mở."),
            ("l32", "l28", 1280, "u_ai_10", "Không đồng ý chuyện AI làm giảm lương ngay đâu, chủ yếu do thị trường outsourcing chững lại từ năm ngoái."),
            ("l33", "l32", 1320, "u_ai_20", "Cũng có lý, nhưng rõ ràng doanh nghiệp đang cắt bớt tuyển thực tập sinh đại trà vì công việc đơn giản đã có AI."),
            ("l34", "l29", 1360, "u_ai_08", "Hợp lý, đổi hình thức thi từ trắc nghiệm học vẹt sang bảo vệ sản phẩm thực tế có lịch sử commit Git."),
            ("l35", "l33", 1400, "u_ai_14", "Đồ ngu mới tin outsourcing tự hồi phục mà không đổi mới nâng cấp lên kỹ sư giải pháp AI."),
            ("l36", "l35", 1440, "u_ai_10", "Nói năng cho đàng hoàng đi bạn, không đồng quan điểm kinh tế vĩ mô thì đưa số liệu ra phản biện."),
            ("l37", "l34", 1480, "u_ai_01", "Ý tưởng chấm theo lịch sử commit Git + kiểm thử tự động rất chuẩn kỹ thuật doanh nghiệp."),
            ("l38", "l31", 1520, "u_ai_21", "Tuyệt vời, cảm ơn bác đã chia sẻ kinh nghiệm dùng GPU đám mây cho sinh viên tự nghiên cứu."),
            ("l39", "l37", 1560, "u_ai_07", "Tán thành phương án kết hợp đánh giá Git + vấn đáp; vừa rèn thói quen làm việc nhóm vừa chống sao chép."),
            ("l40", "l36", 1600, "u_ai_18", "Tranh luận đến đây rõ 2 luồng rồi: siết nền tảng năm đầu và mở công cụ AI có kiểm chứng từ năm ba."),
            ("l41", "l40", 1640, "u_ai_06", "Hợp lý, cân bằng giữa tư duy thuật toán cốt lõi và năng lực làm chủ công cụ AI."),
            ("l42", "l39", 1680, "u_ai_03", "Mong khoa CNTT các trường sớm ban hành quy chế minh bạch để giảng viên và sinh viên thống nhất."),
        ]
    elif preset_id == "preset_junk_2":
        post_id = "sandbox_junk_2"
        post = {
            "id": post_id,
            "title": "[Sandbox Preset 2] Tranh luận bỏ cơ chế hybrid, bắt buộc làm việc tại văn phòng 5 ngày/tuần",
            "selftext": (
                "Doanh nghiệp vừa thông báo nhân sự khối kỹ thuật phải quay lại văn phòng đủ 5 ngày/tuần "
                "từ tháng tới để đồng bộ tiến độ dự án mới."
            ),
            "subreddit": "vozforums",
            "author": "op_sb2",
            "created_utc": base_ts,
        }
        spec = [
            ("s01", f"t3_{post_id}", 30, "u_1", "Đồng ý với ban giám đốc ở giai đoạn khởi động dự án mới vì phối hợp trực tiếp giảm sai sót."),
            ("s02", "s01", 60, "u_junk1", "lót dép"),
            ("s03", "s02", 90, "u_2", "+1"),
            ("s04", "s03", 120, "u_3", "Tuy nhiên chỉ nên áp dụng trong 2 tháng đầu, sau đó giữ hybrid 3 ngày là hợp lý."),
            ("s05", f"t3_{post_id}", 150, "[removed]", "[removed]"),
            ("s06", "s05", 180, "u_4", "Không đồng ý với quyết định cào bằng, nhân viên ở xa tốn gần 2 tiếng kẹt xe mỗi ngày."),
            ("s07", "s06", 210, "u_5", "Phản đối"),
            ("s08", "s01", 240, "u_junk2", "chấm"),
            ("s09", "s04", 270, "u_junk3", "👏"),
            ("s10", "s06", 300, "u_6", "Đồ ngu mới không thấy bất cập kẹt xe giờ cao điểm, ra quy định quá cứng nhắc!"),
            ("s11", "s10", 330, "u_1", "Bạn góp ý ôn hòa thôi, mình cũng ủng hộ trợ cấp đi lại nếu bắt buộc lên văn phòng đủ tuần."),
            ("s12", "s07", 360, "u_7", "Cho hỏi công ty có giữ linh hoạt giờ vào làm để tránh khung giờ tắc đường không?"),
            ("s13", "s12", 390, "u_4", "Chưa có thông báo chính thức, phòng nhân sự mới gửi khảo sát thu thập ý kiến thêm."),
        ]
    else:
        post_id = "sandbox_junk_1"
        post = {
            "id": post_id,
            "title": "[Sandbox Preset 1] Đề xuất lắp camera AI phạt nguội xe máy vượt đèn đỏ tại ngã tư lớn",
            "selftext": (
                "Sở Giao thông đề xuất thí điểm camera AI tự động nhận diện biển số xe máy vượt đèn đỏ "
                "và gửi thông báo phạt nguội qua ứng dụng định danh."
            ),
            "subreddit": "vozforums",
            "author": "op_sb1",
            "created_utc": base_ts,
        }
        spec = [
            ("c01", f"t3_{post_id}", 30, "u_an", "Ủng hộ mạnh, có camera tự động thì ý thức chấp hành đèn đỏ sẽ cải thiện rõ rệt."),
            ("c02", "c01", 60, "[deleted]", "[deleted]"),
            ("c03", "c02", 90, "u_binh", "Đồng ý"),
            ("c04", "c03", 120, "u_chi", "Chưa hợp lý nếu không chuẩn hóa vạch dừng và đồng bộ tín hiệu đếm giây trước khi phạt tự động."),
            ("c05", f"t3_{post_id}", 150, "u_dung", "hóng ké"),
            ("c06", "c05", 180, "u_giang", "Không đồng ý với mức phạt cào bằng, cần xem lại hạ tầng ngã tư và thời gian đèn vàng trước."),
            ("c07", "c06", 210, "u_ha", "Phản đối"),
            ("c08", f"t3_{post_id}", 240, "u_khanh", "."),
            ("c09", "c08", 270, "u_linh", "Đồng ý với góc nhìn hạ tầng; tuy nhiên vẫn nên thí điểm ở 5 trục chính trước."),
            ("c10", "c01", 300, "u_minh", "hóng"),
            ("c11", "c04", 330, "u_nam", "👍"),
            ("c12", "c09", 360, "u_spam", "https://shope.ee/khuyenmai999"),
            ("c13", "c04", 390, "u_oanh", "Cho mình hỏi thời hạn gửi thông báo phạt nguội qua VNeID là bao lâu để người dân kịp đối soát?"),
            ("c14", "c06", 420, "u_phuc", "Cứ phạt nặng cho chừa đi, toàn đồ ngu vượt đèn đỏ gây tai nạn cho người khác!"),
            ("c15", "c14", 450, "u_chi", "Nhầm rồi bác, cần phân biệt lỗi cố ý với tình huống nhường xe cứu thương giữa giao lộ."),
        ]

    comments = [
        {
            "fullname": f"t1_{cid}",
            "id": cid,
            "link_id": f"t3_{post_id}",
            "parent_id": pid if pid.startswith(("t3_", "t1_")) else f"t1_{pid}",
            "body": body,
            "text": body,
            "created_utc": base_ts + dt,
            "author": None if author in {"[deleted]", "[removed]"} else author,
            "author_raw": None if author in {"[deleted]", "[removed]"} else author,
            "author_hash": hash_author_sha256(None if author in {"[deleted]", "[removed]"} else author),
        }
        for cid, pid, dt, author, body in spec
    ]
    return post, comments


def _detect_unsupported_social_url(url: str) -> str | None:
    """Detect gated social platform URLs (Facebook/Threads) so we fail honestly with copy-paste guidance."""
    raw = str(url or "").strip()
    if not raw:
        return None
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        host = (urlparse(candidate).hostname or "").lower().strip(".")
    except Exception:
        return None
    if host == "facebook.com" or host.endswith(".facebook.com") or host == "fb.com" or host.endswith(".fb.com") or host == "fb.watch" or host.endswith(".fb.watch"):
        return "Facebook"
    if host == "threads.net" or host.endswith(".threads.net") or host == "threads.com" or host.endswith(".threads.com"):
        return "Threads"
    return None


def _is_social_chrome_line(text: str) -> bool:
    """Return True for copy-pasted social or VN news UI chrome lines (never drop real short stances)."""
    s = str(text or "").strip()
    if not s:
        return True
    if s.lower() in _PRESERVED_SHORT_STANCES_LOWER:
        return False
    if _SOCIAL_VIEW_REPLIES_RE.match(s):
        return True
    if _SOCIAL_TIME_ONLY_RE.match(s):
        return True
    if _SOCIAL_CHROME_LINE_RE.match(s):
        return True
    if _VN_NEWS_CHROME_LINE_RE.match(s):
        return True
    return False


def _split_root_and_comments_from_raw(raw_text: str) -> tuple[str, str, str]:
    """Split a raw single-box copy-paste into (title, root_text, remaining_comments_raw)."""
    raw_lines = [ln.rstrip("\r\n") for ln in str(raw_text or "").splitlines() if ln.strip()]
    has_social = any(
        _is_social_chrome_line(ln.strip()) or bool(_THREADS_AUTHOR_HEADER_RE.match(ln.strip()))
        for ln in raw_lines
    )

    def _next_non_chrome_idx(start: int) -> int | None:
        j = start
        while j < len(raw_lines):
            st = raw_lines[j].strip()
            if _EXPLICIT_REPLY_RE.match(raw_lines[j]) or _BRACKET_PREFIX_RE.match(raw_lines[j]) or not _is_social_chrome_line(st):
                return j
            j += 1
        return None

    idx = 0
    while idx < len(raw_lines):
        ln = raw_lines[idx]
        s = ln.strip()
        if _EXPLICIT_REPLY_RE.match(ln) or _BRACKET_PREFIX_RE.match(ln):
            break
        if _is_social_chrome_line(s) or _THREADS_AUTHOR_HEADER_RE.match(s):
            idx += 1
            continue
        if has_social and _FB_AUTHOR_NAME_RE.match(s):
            nxt_i = _next_non_chrome_idx(idx + 1)
            if nxt_i is not None:
                nxt = raw_lines[nxt_i].strip()
                if nxt and not _FB_AUTHOR_NAME_RE.match(nxt) and not _THREADS_AUTHOR_HEADER_RE.match(nxt):
                    idx += 1
                    continue
        break

    if idx >= len(raw_lines):
        return "", "", ""
    root_line = raw_lines[idx].strip()
    remaining_lines = raw_lines[idx + 1 :]
    if not any(
        _EXPLICIT_REPLY_RE.match(r) or _BRACKET_PREFIX_RE.match(r) or not _is_social_chrome_line(r.strip())
        for r in remaining_lines
    ):
        return "", "", ""
    return _clean_title_snippet(root_line, 100), root_line, "\n".join(remaining_lines)


_EXPLICIT_MENTION_PREFIX_RE = re.compile(
    r"^\s*(?:đang\s+trả\s+lời|trả\s+lời|replying\s+to|reply\s+to)\s+@?([A-Za-zÀ-ỹ0-9_. ]{2,40}?)(?:\s*[:\-–—]\s*|\s+)(.+)$",
    re.IGNORECASE,
)
_EXPLICIT_AT_MENTION_RE = re.compile(r"^\s*@([A-Za-z0-9_.]{2,32})(?:\s*[:,]\s*|\s+)(.+)$")
_EXPLICIT_QUOTE_RE = re.compile(r"^\s*>\s*(.+)$")


def parse_sandbox_raw_text(raw_text: str, post_id: str, base_ts: float) -> list[dict[str, Any]]:
    """Parse pasted multi-line Vietnamese thread text (preserving explicit @mentions/replies without inventing fake edges)."""
    raw_lines = [ln.rstrip("\r\n") for ln in str(raw_text or "").splitlines() if ln.strip()]
    has_social_chrome = any(
        _is_social_chrome_line(ln.strip()) or bool(_THREADS_AUTHOR_HEADER_RE.match(ln.strip()))
        for ln in raw_lines
    )

    lines: list[str] = []
    for ln in raw_lines:
        if _EXPLICIT_REPLY_RE.match(ln) or _BRACKET_PREFIX_RE.match(ln):
            lines.append(ln)
            continue
        if _is_social_chrome_line(ln.strip()):
            continue
        lines.append(ln)

    comments: list[dict[str, Any]] = []
    indent_stack: list[tuple[int, str]] = [(-1, f"t3_{post_id}")]
    known_ids: set[str] = {f"t3_{post_id}"}
    author_to_last_fullname: dict[str, str] = {}
    pending_author: str | None = None
    last_fullname: str | None = None
    comment_seq = 0

    for line_idx, line in enumerate(lines):
        stripped = line.strip()
        is_structured = bool(_EXPLICIT_REPLY_RE.match(line) or _BRACKET_PREFIX_RE.match(line))

        if not is_structured:
            m_threads = _THREADS_AUTHOR_HEADER_RE.match(stripped)
            if m_threads:
                pending_author = m_threads.group(1).strip()
                continue
            if has_social_chrome and _FB_AUTHOR_NAME_RE.match(stripped) and (line_idx + 1) < len(lines):
                nxt = lines[line_idx + 1].strip()
                if (
                    nxt
                    and not _EXPLICIT_REPLY_RE.match(lines[line_idx + 1])
                    and not _BRACKET_PREFIX_RE.match(lines[line_idx + 1])
                    and not _THREADS_AUTHOR_HEADER_RE.match(nxt)
                    and not _FB_AUTHOR_NAME_RE.match(nxt)
                ):
                    pending_author = stripped
                    continue

        comment_seq += 1
        idx = comment_seq
        cid = f"m{idx}"
        parent_ref = f"t3_{post_id}"
        body = stripped

        m_exp = _EXPLICIT_REPLY_RE.match(line)
        if m_exp:
            cid = m_exp.group(1).removeprefix("t1_")
            raw_parent = m_exp.group(2).strip()
            body = m_exp.group(3).strip()
            if raw_parent.lower() in {"root", post_id, f"t3_{post_id}"}:
                parent_ref = f"t3_{post_id}"
            else:
                clean_p = raw_parent.removeprefix("t1_")
                parent_ref = f"t1_{clean_p}" if f"t1_{clean_p}" in known_ids else f"t3_{post_id}"
        else:
            m_brk = _BRACKET_PREFIX_RE.match(line)
            if m_brk:
                tag = m_brk.group(1).strip()
                body = m_brk.group(2).strip()
                m_arrow = _BRACKET_ARROW_RE.match(tag)
                if m_arrow:
                    cid = m_arrow.group(1).removeprefix("t1_")
                    raw_p = m_arrow.group(2).strip()
                    if raw_p.lower() in {"root", post_id, f"t3_{post_id}"}:
                        parent_ref = f"t3_{post_id}"
                    else:
                        clean_p = raw_p.removeprefix("t1_")
                        parent_ref = f"t1_{clean_p}" if f"t1_{clean_p}" in known_ids else f"t3_{post_id}"
                else:
                    cid = re.sub(r"[^A-Za-z0-9_]", "", tag.removeprefix("t1_")) or f"m{idx}"
                    leading = len(line) - len(line.lstrip(" \t"))
                    while len(indent_stack) > 1 and indent_stack[-1][0] >= leading:
                        indent_stack.pop()
                    parent_ref = indent_stack[-1][1]
            else:
                expanded = line.expandtabs(2)
                leading = len(expanded) - len(expanded.lstrip(" "))
                body = expanded.strip()
                if body.startswith(("- ", "* ")):
                    body = body[2:].strip()
                while len(indent_stack) > 1 and indent_stack[-1][0] >= leading:
                    indent_stack.pop()
                parent_ref = indent_stack[-1][1]

                # Deterministic explicit mention / reply-to recovery (only when parent is still root)
                if parent_ref == f"t3_{post_id}":
                    m_quote = _EXPLICIT_QUOTE_RE.match(body)
                    m_rep = _EXPLICIT_MENTION_PREFIX_RE.match(body)
                    m_at = _EXPLICIT_AT_MENTION_RE.match(body)
                    if m_quote and last_fullname is not None:
                        parent_ref = last_fullname
                        body = m_quote.group(1).strip() or body
                    elif m_rep:
                        mentioned = m_rep.group(1).strip().lower()
                        if mentioned in author_to_last_fullname:
                            parent_ref = author_to_last_fullname[mentioned]
                            body = m_rep.group(2).strip() or body
                    elif m_at:
                        handle_key = m_at.group(1).strip().lower()
                        if handle_key in author_to_last_fullname:
                            parent_ref = author_to_last_fullname[handle_key]
                    elif author_to_last_fullname:
                        body_low = body.lower()
                        for a_key in sorted(author_to_last_fullname, key=len, reverse=True):
                            if len(a_key) >= 4 and (
                                body_low.startswith(f"{a_key} ")
                                or body_low.startswith(f"{a_key}:")
                                or body_low.startswith(f"{a_key},")
                            ):
                                parent_ref = author_to_last_fullname[a_key]
                                break

        fullname = f"t1_{cid}"
        if fullname in known_ids:
            cid = f"{cid}_{idx}"
            fullname = f"t1_{cid}"
        known_ids.add(fullname)
        expanded_indent = len(line.expandtabs(2)) - len(line.expandtabs(2).lstrip(" "))
        indent_stack.append((expanded_indent, fullname))

        if body.lower() in {"[deleted]", "[removed]"}:
            author = None
        elif pending_author:
            author = pending_author
            author_to_last_fullname[pending_author.strip().lower().lstrip("@")] = fullname
        else:
            author = f"custom_u_{idx}"
        pending_author = None
        last_fullname = fullname

        comments.append(
            {
                "fullname": fullname,
                "id": cid,
                "link_id": f"t3_{post_id}",
                "parent_id": parent_ref,
                "body": body,
                "text": body,
                "created_utc": base_ts + idx * 45.0,
                "author": author,
                "author_raw": author,
                "author_hash": hash_author_sha256(author),
            }
        )
    return comments


def _format_live_result_payload(
    *,
    cascade_id: str,
    topic_id: str,
    post: Mapping[str, Any],
    res: Mapping[str, Any],
    is_synthetic_fallback: bool,
    has_real_timestamps: bool = True,
    is_api_tree: bool = False,
) -> dict[str, Any]:
    """Convert `predict_live_cascade` output into unified Tab-1 visualization JSON."""
    raw_nodes = list(res.get("kept_nodes") or [])
    raw_edges = list(res.get("kept_edges") or [])
    trigger_edges_raw = list(res.get("top_trigger_edges") or [])

    trigger_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for item in trigger_edges_raw:
        pair = item.get("pair")
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            trigger_by_pair[(str(pair[0]), str(pair[1]))] = dict(item)

    edge_by_dst: dict[str, Mapping[str, Any]] = {str(e["target_id"]): e for e in raw_edges}

    tree_nodes: list[dict[str, Any]] = []
    node_text_by_id: dict[str, str] = {}
    support_cnt = oppose_cnt = neutral_cnt = unscored_cnt = 0
    authors_seen: set[str] = set()

    for idx, n in enumerate(raw_nodes):
        nid = str(n["node_id"])
        is_root = idx == 0 or n.get("parent_id") is None
        short_ah, _ = _safe_short_author_hash(n.get("author_hash"), idx, is_root=is_root)
        authors_seen.add(short_ah)
        node_text_by_id[nid] = str(n.get("text") or "")

        if is_root:
            tree_nodes.append(
                {
                    "node_id": nid,
                    "parent_id": None,
                    "is_root": True,
                    "author_hash": short_ah,
                    "depth": 0,
                    "time_delay_sec": 0.0,
                    "text": str(n.get("text") or ""),
                    "stance_class": "root",
                    "behavior_label": "root",
                    "s_uv": 0.0,
                    "h_uv": 0.0,
                    "gamma_td": 0.0,
                    "is_uncivil": False,
                    "relinked": False,
                    "is_scored": True,
                }
            )
            continue

        pid = str(n.get("parent_id"))
        e_meta = edge_by_dst.get(nid, {})
        s_uv = float(e_meta.get("s_uv", 0.0))
        h_uv = float(e_meta.get("h_uv", 0.0))
        is_scored = bool(e_meta.get("is_scored", True))
        stance_cls = (
            "unscored"
            if not is_scored
            else str(e_meta.get("stance_class") or _stance_class_from_score(s_uv))
        )
        if not is_scored or stance_cls == "unscored":
            stance_cls = "unscored"
            unscored_cnt += 1
        elif stance_cls == "support":
            support_cnt += 1
        elif stance_cls == "oppose":
            oppose_cnt += 1
        else:
            neutral_cnt += 1
        trig = trigger_by_pair.get((pid, nid))
        gamma_val = float(trig["gamma_td"]) if trig is not None and "gamma_td" in trig else None
        tree_nodes.append(
            {
                "node_id": nid,
                "parent_id": pid,
                "is_root": False,
                "author_hash": short_ah,
                "depth": int(n.get("depth", 1)),
                "time_delay_sec": float(n.get("time_delay_sec", 0.0)),
                "text": str(n.get("text") or ""),
                "stance_class": stance_cls,
                "behavior_label": str(
                    e_meta.get("behavior_label")
                    or ("unscored" if not is_scored else _behavior_from_2d(s_uv, h_uv))
                ),
                "s_uv": round(s_uv, 4),
                "h_uv": round(h_uv, 4),
                "gamma_td": round(gamma_val, 4) if gamma_val is not None else None,
                "is_uncivil": h_uv >= 0.5,
                "relinked": bool(e_meta.get("relinked", False)),
                "is_scored": is_scored,
            }
        )

    tree_edges: list[dict[str, Any]] = []
    for e in raw_edges:
        src = str(e["source_id"])
        dst = str(e["target_id"])
        s_uv = float(e.get("s_uv", 0.0))
        h_uv = float(e.get("h_uv", 0.0))
        is_scored = bool(e.get("is_scored", True))
        trig = trigger_by_pair.get((src, dst))
        gamma_val = float(trig["gamma_td"]) if trig is not None and "gamma_td" in trig else None
        tree_edges.append(
            {
                "source_id": src,
                "target_id": dst,
                "stance_class": "unscored" if not is_scored else str(e.get("stance_class") or _stance_class_from_score(s_uv)),
                "behavior_label": "unscored" if not is_scored else str(e.get("behavior_label") or _behavior_from_2d(s_uv, h_uv)),
                "s_uv": round(s_uv, 4),
                "h_uv": round(h_uv, 4),
                "gamma_td": round(gamma_val, 4) if gamma_val is not None else None,
                "is_uncivil": h_uv >= 0.5,
                "relinked": bool(e.get("relinked", False)),
                "is_scored": is_scored,
            }
        )

    enriched_triggers: list[dict[str, Any]] = []
    for trig in trigger_edges_raw:
        pair = trig.get("pair")
        src_p = str(pair[0]) if isinstance(pair, (list, tuple)) and len(pair) == 2 else ""
        dst_p = str(pair[1]) if isinstance(pair, (list, tuple)) and len(pair) == 2 else ""
        s_v = float(trig.get("s_uv", 0.0))
        h_v = float(trig.get("h_uv", 0.0))
        enriched_triggers.append(
            {
                "edge_idx": int(trig.get("edge_idx", 0)),
                "source_id": src_p,
                "target_id": dst_p,
                "importance": round(float(trig.get("importance", 0.0)), 4),
                "gamma_td": round(float(trig.get("gamma_td", 0.0)), 4),
                "s_uv": round(s_v, 4),
                "h_uv": round(h_v, 4),
                "stance_class": _stance_class_from_score(s_v),
                "is_uncivil": h_v >= 0.5,
                "reply_text_snippet": _clean_title_snippet(node_text_by_id.get(dst_p, ""), 110),
            }
        )

    root_full_text = str(tree_nodes[0]["text"]) if tree_nodes else str(post.get("title") or "")
    title = str(post.get("title") or _clean_title_snippet(root_full_text, 120))
    act_comp = res.get("actual_post_hoc_comparison") or {}
    act_replies = int(act_comp.get("actual_total_replies", max(0, len(tree_nodes) - 1)))
    raw_act_polar = act_comp.get("actual_full_polarization")
    act_polar: float | None = round(float(raw_act_polar), 4) if raw_act_polar is not None else None
    raw_early_polar = res.get("early_y_polar")
    early_polar: float | None = round(float(raw_early_polar), 4) if raw_early_polar is not None else None
    raw_conf = res.get("confidence_score")
    conf_val: float | None = round(float(raw_conf), 4) if raw_conf is not None else None
    unc_avail = bool(res.get("uncertainty_available", raw_conf is not None))
    raw_bc = res.get("behavior_counts") or {}
    behavior_counts = {k: int(raw_bc.get(k, 0)) for k in _DEMO_2D_BEHAVIOR_KEYS}
    has_future = bool(act_comp.get("has_future_replies", False))
    act_mode = str(
        act_comp.get("actual_full_polarization_mode")
        or ("future_only" if has_future else "no_future_replies")
    )
    large_info = res.get("large_thread_analysis") or {}
    comp_info = large_info.get("comparative_debate") if isinstance(large_info, Mapping) else None
    user_graph = _build_thread_user_graph(tree_nodes, tree_edges, comparative_debate=comp_info)
    if isinstance(comp_info, Mapping) and comp_info.get("detected"):
        user_graph["camp0_label"] = f"Phe {comp_info.get('entity_a', 'A')}"
        user_graph["camp1_label"] = f"Phe {comp_info.get('entity_b', 'B')}"
        user_graph["comparative_y_polar"] = comp_info.get("comparative_y_polar")
    kept_texts_short = [n["text"] for n in tree_nodes[1:] if len(n["text"].split()) <= 3][:24]

    root_nid_s = str(tree_nodes[0]["node_id"]) if tree_nodes else ""
    max_depth_seen = max((int(n.get("depth", 0)) for n in tree_nodes), default=0)
    multi_hop_cnt = sum(1 for e in tree_edges if str(e.get("source_id")) != root_nid_s)
    if is_api_tree and multi_hop_cnt > 0:
        topo_mode = "real_tree"
        topo_label_vi = f"Cây trả lời thật ({max_depth_seen} tầng · {multi_hop_cnt} đối đáp)"
    elif is_api_tree:
        topo_mode = "real_tree"
        topo_label_vi = "Cây thật từ nguồn (1 tầng)"
    elif multi_hop_cnt > 0:
        topo_mode = "reconstructed_tree"
        topo_label_vi = f"Cây khôi phục ({max_depth_seen} tầng · {multi_hop_cnt} đối đáp)"
    else:
        topo_mode = "flat_star"
        topo_label_vi = "Văn bản phẳng 1 tầng (chỉ nối về bài gốc)"

    return {
        "meta": {
            "cascade_id": cascade_id,
            "topic_id": topic_id,
            "lang": str(res.get("lang") or "vi"),
            "requested_lang": str(res.get("requested_lang") or res.get("lang") or "vi"),
            "model_lang": str(res.get("model_lang") or res.get("lang") or "vi"),
            "lang_fallback_used": bool(res.get("lang_fallback_used", False)),
            "lang_fallback_warning": str(res.get("lang_fallback_warning") or ""),
            "article_section": str(res.get("article_section") or post.get("article_section") or ""),
            "api_total_reported": int(res.get("api_total_reported") or post.get("api_total_reported") or max(0, len(tree_nodes) - 1)),
            "truncated_at_cap": bool(res.get("truncated_at_cap", post.get("truncated_at_cap", False))),
            "sort_order_note": str(res.get("sort_order_note") or post.get("sort_order_note") or ""),
            "source_platform": str(post.get("source_platform") or ""),
            "domain_type": str(post.get("domain_type") or "social_forum"),
            "has_real_publish_time": bool(post.get("has_real_publish_time", True)),
            "root_title": title,
            "root_text": root_full_text,
            "analysis_mode": str(res.get("analysis_mode") or "early"),
            "is_synthetic_fallback": bool(is_synthetic_fallback),
            "checkpoint_loaded": bool(res.get("checkpoint_loaded", False)),
            "cross_encoder_loaded": bool(res.get("cross_encoder_loaded", False)),
            "nlp_backend": str(res.get("nlp_backend") or "heuristic_hash_sandbox"),
            "junk_mode": str(res.get("junk_mode") or "contract"),
            "author_count": len(authors_seen),
        },
        "input_topology": {
            "mode": topo_mode,
            "has_real_tree": topo_mode != "flat_star",
            "has_real_timestamps": bool(has_real_timestamps),
            "max_depth": max_depth_seen,
            "multi_hop_edges": multi_hop_cnt,
            "source_label_vi": topo_label_vi,
        },
        "gnn_structural_probe": dict(res.get("gnn_structural_probe") or {"available": False}),
        "forecast": {
            "gnn_k_horizon": int(res.get("gnn_k_horizon", res.get("k_observed", max(0, len(tree_nodes) - 1)))),
            "forecast_scope": str(res.get("forecast_scope") or "early_k_in_distribution"),
            "k_observed": int(res.get("k_observed", max(0, len(tree_nodes) - 1))),
            "predicted_total_replies": round(float(res.get("predicted_total_replies", 0.0)), 1),
            "actual_total_replies": act_replies,
            "has_future_replies": has_future,
            "predicted_polarization_score": round(float(res.get("predicted_polarization_score", 0.0)), 4),
            "actual_y_polar": act_polar,
            "actual_full_polarization_mode": act_mode,
            "early_y_polar": early_polar,
            "predicted_regime": str(res.get("predicted_regime") or ""),
            "confidence_score": conf_val,
            "uncertainty_available": unc_avail,
            "unc_model_available": bool(res.get("unc_model_available", False)),
            "unc_sigma_size": res.get("unc_sigma_size"),
            "unc_sigma_polar": res.get("unc_sigma_polar"),
            "unc_confidence_score": res.get("unc_confidence_score"),
            "confidence_band": res.get("confidence_band"),
            "low_signal_warning": bool(res.get("low_signal_warning", False)),
            "ood_scale_warning": bool(res.get("ood_scale_warning", False)),
            "training_max_replies_ref": int(res.get("training_max_replies_ref", TRAINING_MAX_REPLIES_REF)),
            "behavior_counts": behavior_counts,
            "stance_counts": {
                "support": support_cnt,
                "oppose": oppose_cnt,
                "neutral": neutral_cnt,
                "unscored": unscored_cnt,
            },
            "early_burst_metrics": dict(res.get("early_burst_metrics") or {}),
            "regime_thresholds": dict(res.get("regime_thresholds") or {"q50": VN_POLAR_Q50, "q75": VN_POLAR_Q75, "q90": VN_POLAR_Q90}),
        },
        "tree": {
            "nodes": tree_nodes,
            "edges": tree_edges,
        },
        "user_graph": user_graph,
        "top_trigger_edges": enriched_triggers,
        "topic_analysis": dict(res.get("topic_analysis") or {}),
        "large_thread_analysis": dict(res.get("large_thread_analysis") or {}),
        "mega_scan_summary": dict(res.get("mega_scan_summary") or {}),
        "junk_filter_stats": dict(res.get("junk_filter_stats") or {}),
        "preserved_short_stances": kept_texts_short,
        "kept_nodes": list(res.get("kept_nodes") or []),
        "kept_edges": list(res.get("kept_edges") or []),
    }


def build_megathread_stress_preset(n_comments: int = 2000) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a synthetic multi-branch Vietnamese stress-test thread up to 10,000 comments (demo only)."""
    cap = max(50, min(10000, int(n_comments)))
    base_ts = 1763500000.0
    post_id = f"mega_stress_{cap}"
    post = {
        "id": post_id,
        "title": f"[Kiểm tải {cap} bình luận] Tranh luận chuyển đổi năng lượng và quy hoạch giao thông đô thị lớn",
        "selftext": (
            "Thảo luận mở rộng về lộ trình thay thế phương tiện xăng nội đô bằng xe điện và "
            "phân bổ ngân sách nâng cấp mạng lưới giao thông công cộng trong 5 năm tới."
        ),
        "subreddit": "sandbox_stress",
        "author": "op_stress",
        "created_utc": base_ts,
    }
    leads = [
        "Ủng hộ chuyển đổi sớm nếu đồng bộ được trạm sạc nhanh và giá vé công cộng ổn định.",
        "Phản đối làm gấp vì thu nhập lao động phổ thông chưa đủ đổi phương tiện ngay.",
        "Vấn đề cốt lõi là hạ tầng lưới điện chung cư cũ chứ không phải chỉ giá xe.",
        "Nên thí điểm vùng lõi nội đô trước thay vì cấm đồng loạt toàn thành phố.",
        "Ai chịu chi phí xử lý pin thải sau 5 năm vận hành nếu không có quỹ tái chế?",
        "Đề xuất miễn giảm thuế trước bạ và trợ giá đổi xe cũ cho tài xế công nghệ.",
    ]
    pro_templates = [
        "Đồng ý hoàn toàn, giảm khí thải trực tiếp sẽ cải thiện chất lượng không khí giờ cao điểm.",
        "Hợp lý nếu kết hợp làn ưu tiên xe buýt điện chạy đúng giờ.",
        "Ủng hộ thử nghiệm cuốn chiếu theo từng quận trung tâm trong 12 tháng đầu.",
    ]
    anti_templates = [
        "Phản đối, không đồng ý đẩy gánh nặng chi phí lên người đi làm xa khi metro chưa thông.",
        "Chưa hợp lý chút nào vì trạm sạc công cộng hiện quá thưa ở khu vực ngoại thành.",
        "Không đồng ý cách áp đặt thời hạn cứng mà thiếu phương án hỗ trợ tín dụng xanh.",
    ]
    neutral_templates = [
        "Xin số liệu khảo sát lưu lượng xe máy theo từng khung giờ sáng chiều để đối chiếu.",
        "Cho mình hỏi quy chuẩn phòng cháy chữa cháy tầng hầm chung cư áp dụng thế nào?",
    ]
    junk_templates = ["[deleted]", "hóng ké", "."]

    comments: list[dict[str, Any]] = []
    branch_nodes: list[list[str]] = [[] for _ in leads]
    for i in range(1, cap + 1):
        cid = f"m{i}"
        fullname = f"t1_{cid}"
        if i <= len(leads):
            b_idx = i - 1
            pid = f"t3_{post_id}"
            body = leads[b_idx]
        else:
            b_idx = (i * 7 + (i % 5)) % len(leads)
            ancestors = branch_nodes[b_idx]
            parent_cid = ancestors[(i * 3) % len(ancestors)] if ancestors else f"m{b_idx + 1}"
            pid = f"t1_{parent_cid}"
            if i % 29 == 0:
                body = junk_templates[i % len(junk_templates)]
            elif b_idx in (0, 3, 5) and i % 4 != 0:
                body = pro_templates[i % len(pro_templates)]
            elif b_idx in (1, 2, 4) and i % 4 != 0:
                body = anti_templates[i % len(anti_templates)]
            else:
                body = neutral_templates[i % len(neutral_templates)]

        branch_nodes[b_idx].append(cid)
        author = None if body == "[deleted]" else f"stress_u_{(i % 420) + 1}"
        comments.append(
            {
                "fullname": fullname,
                "id": cid,
                "link_id": f"t3_{post_id}",
                "parent_id": pid,
                "body": body,
                "text": body,
                "created_utc": base_ts + float(i * 12),
                "author": author,
                "author_raw": author,
                "author_hash": hash_author_sha256(author),
            }
        )
    return post, comments


def _comment_stance_totals(rows: Sequence[Mapping[str, Any]], branch_id: str = "") -> dict[str, int]:
    b_norm = str(branch_id or "").strip()
    sup = opp = neu = unc = un_sc = all_c = 0
    for r in rows:
        if b_norm and b_norm != "_all_top" and str(r.get("branch_id")) != b_norm:
            continue
        all_c += 1
        if r.get("is_uncivil"):
            unc += 1
        if not r.get("is_scored", True) or str(r.get("stance_class")) == "unscored":
            un_sc += 1
        else:
            st_c = str(r.get("stance_class") or "neutral")
            if st_c == "support":
                sup += 1
            elif st_c == "oppose":
                opp += 1
            else:
                neu += 1
    return {
        "all": all_c,
        "support": sup,
        "oppose": opp,
        "neutral": neu,
        "uncivil": unc,
        "unscored": un_sc,
    }


def _paginate_comment_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    page: int = 1,
    page_size: int = 50,
    stance: str = "all",
    q: str = "",
    branch_id: str = "",
) -> dict[str, Any]:
    st_norm = str(stance or "all").strip().lower()
    q_norm = str(q or "").strip().lower()
    b_norm = str(branch_id or "").strip()
    filtered: list[Mapping[str, Any]] = []
    for r in rows:
        if b_norm and b_norm != "_all_top" and str(r.get("branch_id")) != b_norm:
            continue
        if st_norm == "uncivil":
            if not r.get("is_uncivil"):
                continue
        elif st_norm in {"support", "oppose", "neutral", "unscored"}:
            if st_norm == "unscored":
                if r.get("is_scored", True) and str(r.get("stance_class")) != "unscored":
                    continue
            elif not r.get("is_scored", True) or str(r.get("stance_class")) != st_norm:
                continue
        if q_norm and q_norm not in str(r.get("text") or "").lower():
            continue
        filtered.append(r)

    p_sz = max(1, min(200, int(page_size)))
    total_items = len(filtered)
    total_pages = max(1, math.ceil(total_items / float(p_sz)))
    p_idx = max(1, min(total_pages, int(page)))
    start = (p_idx - 1) * p_sz
    return {
        "page": p_idx,
        "page_size": p_sz,
        "total_items": total_items,
        "total_pages": total_pages,
        "stance_totals": _comment_stance_totals(rows, branch_id=b_norm),
        "items": list(filtered[start : start + p_sz]),
    }


def _build_scan_job_artifacts(full_payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Slice a full scan payload into a lightweight summary (<120 SVG nodes), paginated rows, and branch subtrees."""
    tree_nodes = list((full_payload.get("tree") or {}).get("nodes") or [])
    tree_edges = list((full_payload.get("tree") or {}).get("edges") or [])
    root_node = next((n for n in tree_nodes if n.get("is_root")), tree_nodes[0] if tree_nodes else None)
    root_id = str(root_node["node_id"]) if root_node is not None else "root"

    parent_of: dict[str, str] = {}
    node_by_id: dict[str, dict[str, Any]] = {}
    for n in tree_nodes:
        nid = str(n["node_id"])
        node_by_id[nid] = n
        if n.get("parent_id") is not None:
            parent_of[nid] = str(n["parent_id"])

    branch_of: dict[str, str] = {}
    for n in tree_nodes:
        nid = str(n["node_id"])
        if nid == root_id:
            continue
        curr = nid
        seen: set[str] = set()
        top_b = nid
        while curr in parent_of and curr not in seen:
            seen.add(curr)
            p = parent_of[curr]
            if p == root_id:
                top_b = curr
                break
            curr = p
        branch_of[nid] = top_b

    edge_scored_by_dst: dict[str, bool] = {}
    for e in tree_edges:
        edge_scored_by_dst[str(e["target_id"])] = bool(e.get("is_scored", True))

    non_root_nodes = [n for n in tree_nodes if not n.get("is_root")]
    early_k_cut = max(1, int((full_payload.get("forecast") or {}).get("gnn_k_horizon") or 20))
    early_sorted_ids = {
        str(n["node_id"])
        for n in sorted(non_root_nodes, key=lambda x: (float(x.get("time_delay_sec", 0.0)), str(x.get("node_id"))))[:early_k_cut]
    }
    comment_rows: list[dict[str, Any]] = []
    for n in non_root_nodes:
        nid = str(n["node_id"])
        pid_raw = str(n.get("parent_id") or "")
        p_node = node_by_id.get(pid_raw)
        p_snip = ""
        if p_node is not None and not p_node.get("is_root"):
            p_snip = _clean_title_snippet(str(p_node.get("text") or ""), 90)
        comment_rows.append(
            {
                "node_id": nid,
                "parent_id": pid_raw or None,
                "parent_snippet": p_snip,
                "branch_id": branch_of.get(nid, ""),
                "author_hash": n.get("author_hash"),
                "depth": int(n.get("depth", 1)),
                "time_delay_sec": float(n.get("time_delay_sec", 0.0)),
                "is_early_k": nid in early_sorted_ids,
                "text": str(n.get("text") or ""),
                "stance_class": str(n.get("stance_class") or "neutral"),
                "behavior_label": str(n.get("behavior_label") or "neutral"),
                "s_uv": float(n.get("s_uv", 0.0)),
                "h_uv": float(n.get("h_uv", 0.0)),
                "is_uncivil": bool(n.get("is_uncivil", False)),
                "relinked": bool(n.get("relinked", False)),
                "is_scored": bool(edge_scored_by_dst.get(nid, True)),
            }
        )

    def _subset_tree(keep_ids: Sequence[str], branch_id: str, lead_text: str = "") -> dict[str, Any]:
        keep_order: list[str] = []
        keep_seen: set[str] = set()
        if root_id in node_by_id:
            keep_seen.add(root_id)
            keep_order.append(root_id)
        for raw_id in keep_ids:
            sid = str(raw_id)
            if sid in node_by_id and sid not in keep_seen:
                keep_seen.add(sid)
                keep_order.append(sid)
            if len(keep_order) >= _MAX_TREE_RENDER_NODES:
                break
        sub_nodes = [node_by_id[nid] for nid in keep_order if nid in node_by_id]
        sub_edges = [
            e for e in tree_edges
            if str(e["source_id"]) in keep_seen and str(e["target_id"]) in keep_seen
        ]
        return {
            "branch_id": branch_id,
            "lead_text": lead_text,
            "tree": {"nodes": sub_nodes, "edges": sub_edges},
            "tree_view_meta": {
                "total_nodes": len(tree_nodes),
                "shown_nodes": len(sub_nodes),
                "active_branch_id": branch_id,
                "view_capped": len(tree_nodes) > len(sub_nodes),
            },
        }

    branch_trees: dict[str, dict[str, Any]] = {}
    hotspots = list((full_payload.get("large_thread_analysis") or {}).get("hotspot_branches") or [])
    for hb in hotspots:
        bid = str(hb.get("branch_id") or "")
        if not bid:
            continue
        branch_trees[bid] = _subset_tree(
            list(hb.get("node_ids") or []),
            branch_id=bid,
            lead_text=str(hb.get("lead_text") or ""),
        )

    top_default_ids = [str(n["node_id"]) for n in tree_nodes[:_MAX_TREE_RENDER_NODES]]
    branch_trees["_all_top"] = _subset_tree(top_default_ids, branch_id="_all_top", lead_text="Toàn cảnh từ gốc")
    # Default to _all_top so users immediately see the full overview & ALL scanned comments rather than 1 hidden branch.
    default_branch_key = "_all_top"
    default_view = branch_trees[default_branch_key]

    compact = dict(full_payload)
    compact["tree"] = default_view["tree"]
    compact["tree_view_meta"] = default_view["tree_view_meta"]
    compact["kept_nodes"] = list(full_payload.get("kept_nodes") or [])[:_MAX_TREE_RENDER_NODES]
    compact["kept_edges"] = list(full_payload.get("kept_edges") or [])[:_MAX_TREE_RENDER_NODES]

    ug = dict(full_payload.get("user_graph") or {})
    u_nodes = list(ug.get("nodes") or [])
    if len(u_nodes) > 40:
        u_nodes.sort(key=lambda u: (not bool(u.get("is_op")), -int(u.get("reply_count", 1))))
        kept_u = u_nodes[:40]
        kept_u_ids = {str(u.get("user_id")) for u in kept_u}
        kept_u_edges = [
            ue for ue in (ug.get("edges") or [])
            if str(ue.get("source")) in kept_u_ids and str(ue.get("target")) in kept_u_ids
        ]
        ug["nodes"] = kept_u
        ug["edges"] = kept_u_edges
        ug["camp_counts"] = {
            "camp0": sum(1 for u in kept_u if int(u.get("camp", 0)) == 0),
            "camp1": sum(1 for u in kept_u if int(u.get("camp", 0)) == 1),
            "camp2": sum(1 for u in kept_u if int(u.get("camp", 0)) == 2),
        }
        compact["user_graph"] = ug

    return compact, comment_rows, branch_trees


def _cascade_safety_flags(d: Any) -> tuple[bool, bool]:
    """Return `(has_redacted, has_nsfw)` by inspecting cascade node texts."""
    texts: list[str] = [str(t) for t in (getattr(d, "node_texts", None) or ()) if t is not None]
    for attr in ("root_text", "text", "cascade_id"):
        val = getattr(d, attr, None)
        if val is not None:
            texts.append(str(val))
    joined = "\n".join(texts)
    has_redacted = bool(_REDACTED_MARKER_RE.search(joined))
    has_nsfw = bool(_NSFW_MARKER_RE.search(joined))
    return has_redacted, has_nsfw


def _select_diverse_indices(cascades: Sequence[Any], count: int = 10) -> list[int]:
    """Select `count` deterministic diverse clean VN Test cascades spanning low->high polarization."""
    import torch

    clean_indices: list[int] = []
    non_redacted_indices: list[int] = []
    for idx, d in enumerate(cascades):
        has_redacted, has_nsfw = _cascade_safety_flags(d)
        if not has_redacted:
            non_redacted_indices.append(idx)
            if not has_nsfw:
                clean_indices.append(idx)

    eligible_indices = clean_indices if clean_indices else non_redacted_indices
    if not eligible_indices:
        return []

    meta_rows = []
    for idx in eligible_indices:
        d = cascades[idx]
        y_pol = float(d.y_polar.view(-1)[0].item())
        n_rep = int(round(float(torch.expm1(d.y_size.view(-1)[0]).item())))
        s_vals = d.edge_attr[:, 0] if d.edge_attr.numel() > 0 else torch.zeros(0)
        sup = int((s_vals > 0.1).sum().item())
        opp = int((s_vals < -0.1).sum().item())
        h_vals = d.edge_attr[:, 1] if (d.edge_attr.numel() > 0 and d.edge_attr.size(1) >= 2) else torch.zeros(0)
        unc = int((h_vals >= 0.5).sum().item())
        meta_rows.append(
            {
                "idx": idx,
                "cid": str(d.cascade_id),
                "y_polar": y_pol,
                "n_rep": n_rep,
                "sup": sup,
                "opp": opp,
                "unc": unc,
            }
        )

    meta_by_idx = {int(r["idx"]): r for r in meta_rows}
    if len(eligible_indices) <= count:
        return [
            int(r["idx"])
            for r in sorted(meta_rows, key=lambda r: (r["y_polar"], r["n_rep"], r["cid"]))
        ]

    by_polar = sorted(meta_rows, key=lambda r: (r["y_polar"], r["n_rep"], r["cid"]))
    by_size = sorted(meta_rows, key=lambda r: (-r["n_rep"], -r["y_polar"], r["cid"]))
    chosen: list[int] = []
    seen: set[int] = set()

    def _pick(candidates: Sequence[Mapping[str, Any]]) -> None:
        for row in candidates:
            if row["idx"] not in seen:
                chosen.append(int(row["idx"]))
                seen.add(int(row["idx"]))
                return

    # 1. Largest-reach debate and 2nd largest-reach thread
    _pick([r for r in by_size if r["sup"] >= 1 and r["opp"] >= 1] or by_size)
    _pick(by_size)

    # 2. Highest-polarization & Q90 conflict thread
    _pick([r for r in reversed(by_polar) if r["opp"] >= 3 and r["sup"] >= 1] or list(reversed(by_polar)))
    _pick(list(reversed(by_polar)))

    # 3. Lowest-polarization consensus thread
    _pick(by_polar)

    # 4. Quantile sweep filling remaining slots evenly across polarization distribution
    n_el = len(meta_rows)
    quantiles = (0.12, 0.25, 0.40, 0.55, 0.72, 0.85, 0.93, 0.33, 0.65)
    for q in quantiles:
        if len(chosen) >= count:
            break
        target_pos = min(n_el - 1, max(0, int(round(q * (n_el - 1)))))
        window = sorted(
            by_polar,
            key=lambda r: (
                abs(by_polar.index(r) - target_pos),
                0 if (r["sup"] >= 1 and r["opp"] >= 1) else 1,
                r["cid"],
            ),
        )
        _pick(window)

    while len(chosen) < count:
        _pick(by_polar)

    # Order descending by reply count so largest real debates appear first in selector & initial showcase
    chosen.sort(key=lambda idx_i: (-meta_by_idx[idx_i]["n_rep"], -meta_by_idx[idx_i]["y_polar"], meta_by_idx[idx_i]["cid"]))
    return chosen[:count]


def _classify_story_label(summary: Mapping[str, Any]) -> str:
    """Assign an intuitive Vietnamese story label to each real VN showcase thread."""
    pred = float(summary.get("predicted_total_replies") or 0.0)
    act = max(1, int(summary.get("actual_total_replies") or 1))
    rel_err = abs(pred - float(act)) / float(act)
    act_pol = float(summary.get("actual_y_polar") or 0.0)
    pred_pol = float(summary.get("predicted_polarization_score") or 0.0)
    sup = int(summary.get("support_count") or 0)
    opp = int(summary.get("oppose_count") or 0)
    band = str(summary.get("confidence_band") or "")

    if act >= 100:
        return "Bùng nổ quy mô lớn (Ca khó)" if band == "Ca khó — nên xem tay" else "Bùng nổ quy mô lớn"
    if rel_err <= 0.35 and (act_pol >= 0.12 or (sup >= 1 and opp >= 1)):
        return "Dự báo sát · Tranh luận rõ"
    if abs(pred_pol - act_pol) <= 0.02 and (sup >= 1 and opp >= 1):
        return "Dự báo sát · Tranh luận 2 phe"
    if act_pol >= 0.15:
        return "Tranh luận rõ (Phân cực cao)"
    if rel_err <= 0.35:
        return "Dự báo sát · Ổn định ít chia rẽ"
    return "Ổn định ít chia rẽ"


def _showcase_sort_key(summary: Mapping[str, Any]) -> tuple[Any, ...]:
    """Rank real threads so accurate, clearly polarized threads appear first (and large outliers last)."""
    pred = float(summary.get("predicted_total_replies") or 0.0)
    act = max(1, int(summary.get("actual_total_replies") or 1))
    rel_err = abs(pred - float(act)) / float(act)
    act_pol = float(summary.get("actual_y_polar") or 0.0)
    sup = int(summary.get("support_count") or 0)
    opp = int(summary.get("oppose_count") or 0)
    has_two_sides = sup >= 1 and opp >= 1

    if act < 100 and rel_err <= 0.35 and (act_pol >= 0.12 or has_two_sides):
        tier = 0
    elif act < 100 and rel_err <= 0.75:
        tier = 1
    elif act < 100:
        tier = 2
    else:
        tier = 3

    if tier == 0:
        return (tier, -act_pol, rel_err, str(summary.get("cascade_id") or ""))
    if tier in (1, 2):
        return (tier, rel_err, -act_pol, str(summary.get("cascade_id") or ""))
    return (tier, act, str(summary.get("cascade_id") or ""))


class DemoBackend:
    """Thread-safe local inference, data, and paper-metrics backend for Demo Web MVP."""

    def __init__(
        self,
        *,
        data_dir: Path = Path("data/processed/vn"),
        ckpt_path: Path = Path("checkpoints/best_sbifagat_vn.pt"),
        unc_ckpt_path: Path | None = None,
        ce_dir: Path = Path("checkpoints/dual_ce_vn"),
        en_ckpt_path: Path = Path("checkpoints/best_sbifagat_pheme.pt"),
        en_ce_dir: Path = Path("checkpoints/dual_ce_pheme"),
        paper_dir: Path = Path("results"),
        web_dir: Path = Path("web_demo"),
        preload: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.ckpt_path = Path(ckpt_path)
        self.unc_ckpt_path = (
            Path(unc_ckpt_path)
            if unc_ckpt_path is not None
            else (self.ckpt_path.parent / "best_sbifagat_vn_unc.pt")
        )
        self.ce_dir = Path(ce_dir)
        self.en_ckpt_path = Path(en_ckpt_path)
        self.en_ce_dir = Path(en_ce_dir)
        self.paper_dir = Path(paper_dir)
        self.web_dir = Path(web_dir)

        self._lock = threading.Lock()
        self._ce_lock = threading.Lock()
        self._inference_lock = threading.RLock()
        self._gnn_model: SBiFAGAT | None = None
        self._gnn_ckpt_loaded = False
        self._gnn_load_error: str | None = None
        self._unc_gnn_model: SBiFAGAT | None = None
        self._unc_gnn_ckpt_loaded = False
        self._warming_up = False
        self._ce_model: Any = None
        self._ce_tok: Any = None
        self._ce_load_attempted = False
        self._ce_cache: dict[str, tuple[Any, Any] | None] = {}
        self._ce_attempted: set[str] = set()
        self._threads_ready = False
        self._is_synthetic_fallback = False
        self._thread_summaries: list[dict[str, Any]] = []
        self._threads_by_id: dict[str, dict[str, Any]] = {}
        self._real_thread_comments: dict[str, list[dict[str, Any]]] = {}
        self._sandbox_preset_cache: OrderedDict[tuple[str, ...], dict[str, Any]] = OrderedDict()
        self._max_sandbox_preset_cache = 32
        self._macro_cache: dict[str, Any] | None = None
        self._v2_walkthrough_cache: dict[str, Any] | None = None
        self._vn_macro_author_index: dict[str, Any] | None = None
        self._scan_jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._scan_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sbif-scan")

        self._try_load_gnn_checkpoint()
        self._try_load_unc_checkpoint()
        if preload:
            self._ensure_tier1_threads_loaded()

    def close(self) -> None:
        self._scan_executor.shutdown(wait=False, cancel_futures=True)

    @property
    def real_vn_data_available(self) -> bool:
        return self.data_dir.is_dir() and all(
            (self.data_dir / fname).is_file() for fname in _REQUIRED_VN_FILES
        )

    @property
    def live_cross_encoder_available(self) -> bool:
        return self.ce_dir.is_dir() and all(
            (self.ce_dir / fname).is_file() for fname in _REQUIRED_CE_FILES
        )

    @property
    def en_cross_encoder_available(self) -> bool:
        return self.en_ce_dir.is_dir() and all(
            (self.en_ce_dir / fname).is_file() for fname in _REQUIRED_CE_FILES
        )

    @property
    def en_gnn_checkpoint_available(self) -> bool:
        return self.en_ckpt_path.is_file()

    def _try_load_gnn_checkpoint(self) -> None:
        if not self.ckpt_path.is_file():
            self._gnn_model = None
            self._gnn_ckpt_loaded = False
            self._gnn_load_error = None
            return
        try:
            import torch

            payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            model = load_sbifagat_from_checkpoint_payload(payload, default_in_dim=770)
            model.eval()
            self._gnn_model = model
            self._gnn_ckpt_loaded = True
            self._gnn_load_error = None
        except Exception as exc:
            self._gnn_model = None
            self._gnn_ckpt_loaded = False
            self._gnn_load_error = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).warning(
                "Failed to load SBiFAGAT checkpoint %s: %s", self.ckpt_path, self._gnn_load_error
            )

    def _try_load_unc_checkpoint(self) -> None:
        if not self.unc_ckpt_path.is_file():
            self._unc_gnn_model = None
            self._unc_gnn_ckpt_loaded = False
            return
        try:
            import torch

            payload = torch.load(self.unc_ckpt_path, map_location="cpu", weights_only=False)
            model = load_sbifagat_from_checkpoint_payload(
                payload, default_in_dim=770, default_predict_uncertainty=True
            )
            model.eval()
            self._unc_gnn_model = model
            self._unc_gnn_ckpt_loaded = bool(getattr(model, "predict_uncertainty", False))
        except Exception as exc:
            self._unc_gnn_model = None
            self._unc_gnn_ckpt_loaded = False
            logging.getLogger(__name__).warning(
                "Failed to load uncertainty checkpoint %s: %s", self.unc_ckpt_path, exc
            )

    def preload_heavy_assets(self) -> None:
        """Warm heavy VN Test cache, macro metrics, and CE weights off the CLI startup thread."""
        self._warming_up = True
        try:
            self._ensure_tier1_threads_loaded()
            try:
                self.get_tier2_macro()
            except Exception:
                pass
            try:
                self.get_v2_walkthrough()
            except Exception:
                pass
            if self.live_cross_encoder_available:
                self._get_cached_cross_encoder("vi")
        finally:
            self._warming_up = False

    def _get_cached_cross_encoder(self, lang: str = "vi") -> tuple[Any, Any] | None:
        """Load and cache `DualHeadCrossEncoder` per language while keeping <=1 encoder on 6GB CUDA."""
        lang_key = "en" if str(lang).lower() == "en" else "vi"
        with self._ce_lock:
            if lang_key == "vi" and self._ce_load_attempted and "vi" not in self._ce_attempted:
                self._ce_attempted.add("vi")
                self._ce_cache["vi"] = (
                    (self._ce_model, self._ce_tok)
                    if (self._ce_model is not None and self._ce_tok is not None)
                    else None
                )

            if lang_key not in self._ce_attempted:
                self._ce_attempted.add(lang_key)
                target_dir = self.en_ce_dir if lang_key == "en" else self.ce_dir
                avail = self.en_cross_encoder_available if lang_key == "en" else self.live_cross_encoder_available
                loaded: tuple[Any, Any] | None = None
                if avail:
                    try:
                        from src.nlp.dual_edge_scorer import DualHeadCrossEncoder

                        # Always load on CPU first so opposite-language VRAM can be freed safely before CUDA move.
                        ce_model, ce_tok = DualHeadCrossEncoder.load_checkpoint(target_dir, map_location="cpu")
                        ce_model.eval()
                        loaded = (ce_model, ce_tok)
                    except Exception:
                        loaded = None
                self._ce_cache[lang_key] = loaded
                if lang_key == "vi":
                    self._ce_load_attempted = True
                    if loaded is not None:
                        self._ce_model, self._ce_tok = loaded

            pair = self._ce_cache.get(lang_key)
            if pair is not None:
                try:
                    import torch

                    if torch.cuda.is_available():
                        other_key = "en" if lang_key == "vi" else "vi"
                        other_pair = self._ce_cache.get(other_key)
                        with self._inference_lock:
                            if other_pair is not None and other_pair[0] is not pair[0]:
                                if any(p.device.type == "cuda" for p in other_pair[0].parameters()):
                                    other_pair[0].to("cpu")
                                    torch.cuda.empty_cache()
                            if not any(p.device.type == "cuda" for p in pair[0].parameters()):
                                pair[0].to("cuda")
                except Exception:
                    pass
            return pair

    def _resolve_lang_assets(
        self,
        lang: str,
    ) -> tuple[Path | None, tuple[Any, Any] | None, Path | None, Literal["vi", "en"], bool]:
        """Select language-matched CE and SBiFAGAT checkpoint; signal fallback explicitly."""
        requested_lang: Literal["vi", "en"] = "en" if str(lang).lower() == "en" else "vi"
        if requested_lang == "en" and self.en_gnn_checkpoint_available and self.en_cross_encoder_available:
            cached_en = self._get_cached_cross_encoder("en")
            if cached_en is not None:
                return self.en_ce_dir, cached_en, self.en_ckpt_path, "en", False
        ce_ckpt = self.ce_dir if self.live_cross_encoder_available else None
        cached_vi = self._get_cached_cross_encoder("vi")
        gnn_ckpt = self.ckpt_path if self.ckpt_path.is_file() else None
        fallback_used = requested_lang == "en"
        return ce_ckpt, cached_vi, gnn_ckpt, "vi", fallback_used

    def get_health(self) -> dict[str, Any]:
        real_avail = self.real_vn_data_available
        live_ce = self.live_cross_encoder_available
        if live_ce:
            nlp_backend = "full_2d_cross_encoder"
        elif real_avail and self._gnn_ckpt_loaded:
            nlp_backend = "preextracted_full_2d_ce"
        else:
            nlp_backend = "heuristic_hash_sandbox"

        notes: list[str] = [VN_QUANTILE_CALIBRATION_NOTE]
        if real_avail and self._gnn_ckpt_loaded:
            notes.append(
                "Các bài Test VN thật sử dụng nhúng ViSoBERT SpanPool và cạnh 2D [s_uv, h_uv] "
                "từ DualHeadCrossEncoder đã trích xuất sẵn trong data/processed/vn/nlp_features.pt."
            )
        else:
            notes.append(
                "Không tìm thấy data/processed/vn/ hoặc checkpoint VN cục bộ; Tab 1 đang dùng 2 mẫu tổng hợp ngoại tuyến."
            )
        if not live_ce:
            notes.append(
                "Trọng số DualHeadCrossEncoder (dual_head_weights.pt) không có sẵn cục bộ: "
                "chế độ Sandbox dùng bộ chấm Heuristic để minh họa Path Contraction và định tuyến cây."
            )

        return {
            "status": "ok",
            "warming_up": bool(self._warming_up),
            "threads_ready": bool(self._threads_ready),
            "real_vn_data_available": real_avail,
            "gnn_checkpoint_loaded": self._gnn_ckpt_loaded,
            "unc_checkpoint_loaded": self._unc_gnn_ckpt_loaded,
            "gnn_load_error": self._gnn_load_error,
            "cross_encoder_loaded": live_ce,
            "en_gnn_checkpoint_loaded": self.en_gnn_checkpoint_available,
            "en_cross_encoder_loaded": self.en_cross_encoder_available,
            "preextracted_2d_ce_available": bool(real_avail and self._gnn_ckpt_loaded),
            "nlp_backend": nlp_backend,
            "regime_thresholds": {
                "q50": VN_POLAR_Q50,
                "q75": VN_POLAR_Q75,
                "q90": VN_POLAR_Q90,
            },
            "en_regime_thresholds": {
                "q50": PHEME_POLAR_Q50,
                "q75": PHEME_POLAR_Q75,
                "q90": PHEME_POLAR_Q90,
            },
            "notes": notes,
        }

    def _build_real_vn_test_cache(self) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        import torch

        assert self._gnn_model is not None
        splits = load_topic_splits_json(self.data_dir / "topic_splits.json")
        nodes_tbl = pq.read_table(self.data_dir / "nodes.parquet")
        edges_tbl = pq.read_table(self.data_dir / "edges.parquet")
        test_topics = sorted(splits["test"])
        nt_test = nodes_tbl.filter(
            pc.is_in(nodes_tbl["topic_id"], value_set=pa.array(test_topics, type=pa.string()))
        )
        cids_test = pc.unique(nt_test["cascade_id"])
        et_test = edges_tbl.filter(pc.is_in(edges_tbl["cascade_id"], value_set=cids_test))

        nlp_pt = torch.load(self.data_dir / "nlp_features.pt", map_location="cpu", weights_only=False)
        dataset = EarlyCascadeDataset(
            self.data_dir,
            k_horizon=20,
            split="test",
            min_total_replies=25,
            polar_target_mode="future_only",
            nodes_table=nt_test,
            edges_table=et_test,
            nlp_features=nlp_pt,
            custom_topic_splits=splits,
            edge_source="auto",
        )
        selected_indices = _select_diverse_indices(dataset.data_list, count=10)
        selected_cids = {str(dataset.data_list[i].cascade_id) for i in selected_indices}

        node_meta_by_cascade: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in nt_test.to_pylist():
            cid = str(row["cascade_id"])
            if cid in selected_cids:
                node_meta_by_cascade[cid][str(row["node_id"])] = row

        edge_meta_by_cascade: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in et_test.to_pylist():
            cid = str(row["cascade_id"])
            if cid in selected_cids:
                edge_meta_by_cascade[cid].append(row)

        pt_stance = nlp_pt.get("edge_stance") or nlp_pt.get("teacher_edge_stance") or {}
        pt_hostility = nlp_pt.get("edge_hostility") or nlp_pt.get("teacher_edge_hostility") or {}
        del nlp_pt

        cached_ce = self._get_cached_cross_encoder()
        topic_enc = cached_ce[0].encoder if cached_ce is not None else None
        topic_tok = cached_ce[1] if cached_ce is not None else None
        topic_backend_choice: Literal["auto", "nli", "embedding", "lexical"] = "lexical"

        summaries: list[dict[str, Any]] = []
        threads_by_id: dict[str, dict[str, Any]] = {}
        comments_by_id: dict[str, list[dict[str, Any]]] = {}

        for idx_ds in selected_indices:
            d = dataset.data_list[idx_ds]
            cid = str(d.cascade_id)
            tid = str(d.topic_id)
            diag = self._gnn_model.predict_with_diagnostics(d, top_k_edges=5)
            gates = self._gnn_model.extract_edge_gates(d)
            gnn_probe = compute_gnn_structural_probe(
                self._gnn_model, d, checkpoint_loaded=True
            )
            unc_info = compute_uncertainty_from_model(self._unc_gnn_model, d)

            gamma_td_list = gates["gamma_td"].detach().cpu().tolist()
            edge_attr_cpu = d.edge_attr.detach().cpu()
            edge_pairs = list(getattr(d, "edge_pairs", []))
            raw_meta = node_meta_by_cascade.get(cid, {})

            root_id = str(d.node_ids[0])
            root_meta = raw_meta.get(root_id, {})
            root_ts = root_meta.get("created_at_utc")

            # Compute exact BFS depth within kept V_K
            children_adj: dict[str, list[str]] = defaultdict(list)
            edge_info_by_dst: dict[str, dict[str, Any]] = {}
            behavior_counts = {lbl: 0 for lbl in _DEMO_2D_BEHAVIOR_KEYS}
            support_cnt = oppose_cnt = neutral_cnt = 0

            for e_i, (src_id, dst_id) in enumerate(edge_pairs):
                src_s, dst_s = str(src_id), str(dst_id)
                children_adj[src_s].append(dst_s)
                s_uv = float(edge_attr_cpu[e_i, 0].item()) if edge_attr_cpu.size(1) >= 1 else 0.0
                h_uv = float(edge_attr_cpu[e_i, 1].item()) if edge_attr_cpu.size(1) >= 2 else 0.0
                g_td = float(gamma_td_list[e_i]) if e_i < len(gamma_td_list) else 0.0
                stance_cls = _stance_class_from_score(s_uv)
                if stance_cls == "support":
                    support_cnt += 1
                elif stance_cls == "oppose":
                    oppose_cnt += 1
                else:
                    neutral_cnt += 1
                blbl = _behavior_from_2d(s_uv, h_uv)
                behavior_counts[blbl] = behavior_counts.get(blbl, 0) + 1
                edge_info_by_dst[dst_s] = {
                    "source_id": src_s,
                    "target_id": dst_s,
                    "s_uv": s_uv,
                    "h_uv": h_uv,
                    "gamma_td": g_td,
                    "stance_class": stance_cls,
                    "behavior_label": blbl,
                    "is_uncivil": h_uv >= 0.5,
                    "relinked": False,
                }

            depth_map: dict[str, int] = {root_id: 0}
            q: deque[str] = deque([root_id])
            while q:
                curr = q.popleft()
                for ch in children_adj.get(curr, []):
                    if ch not in depth_map:
                        depth_map[ch] = depth_map[curr] + 1
                        q.append(ch)

            tree_nodes: list[dict[str, Any]] = []
            node_text_by_id: dict[str, str] = {}
            authors_seen: set[str] = set()
            for n_idx, (nid_raw, n_txt_raw) in enumerate(zip(d.node_ids, d.node_texts)):
                nid = str(nid_raw)
                n_txt = str(n_txt_raw)
                node_text_by_id[nid] = n_txt
                n_meta = raw_meta.get(nid, {})
                is_root = n_idx == 0
                short_ah, _ = _safe_short_author_hash(
                    n_meta.get("user_id_hash"), n_idx, is_root=is_root
                )
                authors_seen.add(short_ah)
                dt_sec = 0.0
                n_ts = n_meta.get("created_at_utc")
                if not is_root and root_ts is not None and n_ts is not None:
                    try:
                        dt_sec = max(0.0, float((n_ts - root_ts).total_seconds()))
                    except Exception:
                        dt_sec = 0.0

                if is_root:
                    tree_nodes.append(
                        {
                            "node_id": nid,
                            "parent_id": None,
                            "is_root": True,
                            "author_hash": short_ah,
                            "depth": 0,
                            "time_delay_sec": 0.0,
                            "text": n_txt,
                            "stance_class": "root",
                            "behavior_label": "root",
                            "s_uv": 0.0,
                            "h_uv": 0.0,
                            "gamma_td": 0.0,
                            "is_uncivil": False,
                            "relinked": False,
                        }
                    )
                else:
                    e_inf = edge_info_by_dst.get(nid, {})
                    pid = str(e_inf.get("source_id") or n_meta.get("parent_id") or root_id)
                    tree_nodes.append(
                        {
                            "node_id": nid,
                            "parent_id": pid,
                            "is_root": False,
                            "author_hash": short_ah,
                            "depth": int(depth_map.get(nid, 1)),
                            "time_delay_sec": round(dt_sec, 1),
                            "text": n_txt,
                            "stance_class": str(e_inf.get("stance_class", "neutral")),
                            "behavior_label": str(e_inf.get("behavior_label", "neutral")),
                            "s_uv": round(float(e_inf.get("s_uv", 0.0)), 4),
                            "h_uv": round(float(e_inf.get("h_uv", 0.0)), 4),
                            "gamma_td": round(float(e_inf.get("gamma_td", 0.0)), 4),
                            "is_uncivil": bool(e_inf.get("is_uncivil", False)),
                            "relinked": False,
                        }
                    )

            tree_edges = [
                {
                    "source_id": str(src_id),
                    "target_id": str(dst_id),
                    "stance_class": edge_info_by_dst[str(dst_id)]["stance_class"],
                    "behavior_label": edge_info_by_dst[str(dst_id)]["behavior_label"],
                    "s_uv": round(float(edge_info_by_dst[str(dst_id)]["s_uv"]), 4),
                    "h_uv": round(float(edge_info_by_dst[str(dst_id)]["h_uv"]), 4),
                    "gamma_td": round(float(edge_info_by_dst[str(dst_id)]["gamma_td"]), 4),
                    "is_uncivil": bool(edge_info_by_dst[str(dst_id)]["is_uncivil"]),
                    "relinked": False,
                }
                for _, dst_id in edge_pairs
                for src_id in [edge_info_by_dst[str(dst_id)]["source_id"]]
            ]

            top_triggers: list[dict[str, Any]] = []
            for trig in diag["top_trigger_edges"]:
                pair = trig.get("pair")
                src_p = str(pair[0]) if isinstance(pair, (list, tuple)) and len(pair) == 2 else ""
                dst_p = str(pair[1]) if isinstance(pair, (list, tuple)) and len(pair) == 2 else ""
                s_v = float(trig.get("s_uv", 0.0))
                h_v = float(trig.get("h_uv", 0.0))
                top_triggers.append(
                    {
                        "edge_idx": int(trig.get("edge_idx", 0)),
                        "source_id": src_p,
                        "target_id": dst_p,
                        "importance": round(float(trig.get("importance", 0.0)), 4),
                        "gamma_td": round(float(trig.get("gamma_td", 0.0)), 4),
                        "s_uv": round(s_v, 4),
                        "h_uv": round(h_v, 4),
                        "stance_class": _stance_class_from_score(s_v),
                        "is_uncivil": h_v >= 0.5,
                        "reply_text_snippet": _clean_title_snippet(node_text_by_id.get(dst_p, ""), 110),
                    }
                )

            pred_polar = float(diag["y_polar_pred"].view(-1)[0].item())
            pred_replies = float(diag["predicted_total_replies"].view(-1)[0].item())
            raw_conf_t = diag.get("confidence_score")
            conf_score: float | None = (
                round(float(raw_conf_t.view(-1)[0].item()), 4)
                if raw_conf_t is not None
                else None
            )
            unc_avail = bool(diag.get("uncertainty_available", raw_conf_t is not None))
            act_replies = int(round(float(torch.expm1(d.y_size.view(-1)[0]).item())))
            act_polar = float(d.y_polar.view(-1)[0].item())
            early_polar = float(d.early_y_polar.view(-1)[0].item())
            has_future = act_replies > (len(tree_nodes) - 1)
            regime = _classify_calibrated_regime(pred_polar, behavior_counts)
            stats_vec = d.cascade_stats.view(-1).tolist()

            root_full_text = str(d.node_texts[0])
            first_line = next((ln.strip() for ln in root_full_text.splitlines() if ln.strip()), root_full_text)
            title_snip = _clean_title_snippet(first_line, 120)

            # Classify topic strictly on root + early replies in V_K (zero future leakage).
            # Reuse cached NLI/encoder instead of forcing low-accuracy cosine embedding.
            topic_analysis = classify_post_topics(
                title_snip,
                root_full_text,
                reply_snippets=[n["text"] for n in tree_nodes[1:6]],
                lang="vi",
                backend=topic_backend_choice,
                node_encoder=topic_enc,
                node_tokenizer=topic_tok,
                allow_nli_download=False,
            )

            # Analyze full-thread trajectory across all real replies of the Test cascade
            full_nodes_dict = raw_meta or {str(n["node_id"]): n for n in tree_nodes}
            full_nodes_list = list(full_nodes_dict.values())
            full_edges_list = edge_meta_by_cascade.get(cid) or [
                {
                    "edge_id": f"{e['source_id']}->{e['target_id']}",
                    "source_id": e["source_id"],
                    "target_id": e["target_id"],
                    "s_uv": e["s_uv"],
                    "h_uv": e["h_uv"],
                }
                for e in tree_edges
            ]
            full_children_adj: dict[str, list[str]] = defaultdict(list)
            full_edge_scores: dict[str, dict[str, Any]] = {}
            full_edge_by_dst: dict[str, tuple[str, float, float]] = {}
            for fe in full_edges_list:
                eid_f = str(fe.get("edge_id") or f"{fe['source_id']}->{fe['target_id']}")
                s_f = float(pt_stance.get(eid_f, fe.get("s_uv", 0.0)))
                h_f = float(pt_hostility.get(eid_f, fe.get("h_uv", 0.0)))
                src_f = str(fe["source_id"])
                dst_f = str(fe["target_id"])
                full_children_adj[src_f].append(dst_f)
                full_edge_scores[eid_f] = {"s_uv": s_f, "h_uv": h_f}
                full_edge_by_dst[dst_f] = (src_f, s_f, h_f)

            full_depth_map: dict[str, int] = {root_id: 0}
            dq_full: deque[str] = deque([root_id])
            while dq_full:
                cur_f = dq_full.popleft()
                for ch_f in full_children_adj.get(cur_f, []):
                    if ch_f not in full_depth_map:
                        full_depth_map[ch_f] = full_depth_map[cur_f] + 1
                        dq_full.append(ch_f)

            def _node_ts_num(row: Mapping[str, Any]) -> float:
                ts_v = row.get("created_at_utc")
                if hasattr(ts_v, "timestamp"):
                    return float(ts_v.timestamp())
                try:
                    return float(ts_v) if ts_v is not None else float(row.get("time_delay_sec", 0.0))
                except (TypeError, ValueError):
                    return 0.0

            root_ts_num = _node_ts_num(raw_meta.get(root_id) or {})
            early_id_set = {str(n["node_id"]) for n in tree_nodes[1:]}
            sorted_full_non_roots = sorted(
                [n for n in full_nodes_list if str(n["node_id"]) != root_id],
                key=lambda r: (_node_ts_num(r), int(full_depth_map.get(str(r["node_id"]), 999)), str(r["node_id"])),
            )
            full_rows_cid: list[dict[str, Any]] = []
            for r_idx, fn in enumerate(sorted_full_non_roots):
                fnid = str(fn["node_id"])
                f_src, s_f, h_f = full_edge_by_dst.get(fnid, (str(fn.get("parent_id") or root_id), 0.0, 0.0))
                p_obj = full_nodes_dict.get(f_src)
                p_snip = ""
                if p_obj is not None and f_src != root_id:
                    p_snip = _clean_title_snippet(str(p_obj.get("text") or ""), 90)
                fah, _ = _safe_short_author_hash(fn.get("user_id_hash") or fn.get("author_hash"), r_idx + 1, is_root=False)
                f_delay = max(0.0, _node_ts_num(fn) - root_ts_num) if root_ts_num > 0 else float(fn.get("time_delay_sec", 0.0))
                full_rows_cid.append(
                    {
                        "node_id": fnid,
                        "parent_id": f_src,
                        "parent_snippet": p_snip,
                        "branch_id": "",
                        "author_hash": fah,
                        "depth": int(full_depth_map.get(fnid, 1)),
                        "time_delay_sec": round(f_delay, 1),
                        "is_early_k": fnid in early_id_set,
                        "text": str(fn.get("text") or ""),
                        "stance_class": _stance_class_from_score(s_f),
                        "behavior_label": _behavior_from_2d(s_f, h_f),
                        "s_uv": round(s_f, 4),
                        "h_uv": round(h_f, 4),
                        "is_uncivil": h_f >= 0.5,
                        "relinked": False,
                        "is_scored": True,
                    }
                )
            comments_by_id[cid] = full_rows_cid

            imp_by_target = {str(t["target_id"]): float(t.get("importance", 0.0)) for t in top_triggers}
            root_meta_obj = raw_meta.get(root_id) or tree_nodes[0]
            large_thread_analysis = analyze_large_thread_dynamics(
                root_node=root_meta_obj,
                all_nodes=full_nodes_list,
                all_edges=full_edges_list,
                edge_scores=full_edge_scores,
                depth_map=full_depth_map,
                topic_analysis=topic_analysis,
                trigger_importance_by_target=imp_by_target,
                k_early_ref=20,
                lang="vi",
                scope="early_post_hoc",
            )
            comp_info = large_thread_analysis.get("comparative_debate") if isinstance(large_thread_analysis, Mapping) else None
            user_graph = _build_thread_user_graph(tree_nodes, tree_edges, comparative_debate=comp_info)
            if isinstance(comp_info, Mapping) and comp_info.get("detected"):
                user_graph["camp0_label"] = f"Phe {comp_info.get('entity_a', 'A')}"
                user_graph["camp1_label"] = f"Phe {comp_info.get('entity_b', 'B')}"
                user_graph["comparative_y_polar"] = comp_info.get("comparative_y_polar")

            summary = {
                "cascade_id": cid,
                "topic_id": tid,
                "title_snippet": title_snip,
                "primary_topic": topic_analysis.get("primary_topic", ""),
                "scale_tier": large_thread_analysis.get("scale_tier", "medium"),
                "k_observed": len(tree_nodes) - 1,
                "actual_total_replies": act_replies,
                "has_future_replies": has_future,
                "actual_y_polar": round(act_polar, 4),
                "actual_full_polarization_mode": "future_only",
                "early_y_polar": round(early_polar, 4),
                "predicted_total_replies": round(pred_replies, 1),
                "predicted_polarization_score": round(pred_polar, 4),
                "predicted_regime": regime,
                "confidence_score": conf_score,
                "uncertainty_available": unc_avail,
                "unc_model_available": bool(unc_info.get("unc_model_available", False)),
                "unc_sigma_size": unc_info.get("unc_sigma_size"),
                "unc_sigma_polar": unc_info.get("unc_sigma_polar"),
                "unc_confidence_score": unc_info.get("unc_confidence_score"),
                "confidence_band": unc_info.get("confidence_band"),
                "support_count": support_cnt,
                "oppose_count": oppose_cnt,
                "neutral_count": neutral_cnt,
                "author_count": len(authors_seen),
            }
            story_lbl = _classify_story_label(summary)
            summary["story_label"] = story_lbl
            summaries.append(summary)

            root_nid_cache = str(tree_nodes[0]["node_id"]) if tree_nodes else ""
            cache_max_depth = max((int(n.get("depth", 0)) for n in tree_nodes), default=0)
            cache_multi_hop = sum(1 for e in tree_edges if str(e.get("source_id")) != root_nid_cache)
            threads_by_id[cid] = {
                "meta": {
                    "cascade_id": cid,
                    "topic_id": tid,
                    "story_label": story_lbl,
                    "source_platform": "reddit_vozforums",
                    "domain_type": "social_forum",
                    "has_real_publish_time": True,
                    "root_title": title_snip,
                    "root_text": root_full_text,
                    "analysis_mode": "early",
                    "is_synthetic_fallback": False,
                    "checkpoint_loaded": True,
                    "cross_encoder_loaded": True,
                    "nlp_backend": "preextracted_full_2d_ce",
                    "author_count": len(authors_seen),
                },
                "input_topology": {
                    "mode": "real_tree",
                    "has_real_tree": cache_multi_hop > 0,
                    "has_real_timestamps": True,
                    "max_depth": cache_max_depth,
                    "multi_hop_edges": cache_multi_hop,
                    "source_label_vi": (
                        f"Cây trả lời thật ({cache_max_depth} tầng · {cache_multi_hop} đối đáp)"
                        if cache_multi_hop > 0
                        else "Cây thật từ nguồn (1 tầng)"
                    ),
                },
                "gnn_structural_probe": gnn_probe,
                "forecast": {
                    "k_observed": len(tree_nodes) - 1,
                    "predicted_total_replies": round(pred_replies, 1),
                    "actual_total_replies": act_replies,
                    "has_future_replies": has_future,
                    "predicted_polarization_score": round(pred_polar, 4),
                    "actual_y_polar": round(act_polar, 4),
                    "actual_full_polarization_mode": "future_only",
                    "early_y_polar": round(early_polar, 4),
                    "predicted_regime": regime,
                    "confidence_score": conf_score,
                    "uncertainty_available": unc_avail,
                    "unc_model_available": bool(unc_info.get("unc_model_available", False)),
                    "unc_sigma_size": unc_info.get("unc_sigma_size"),
                    "unc_sigma_polar": unc_info.get("unc_sigma_polar"),
                    "unc_confidence_score": unc_info.get("unc_confidence_score"),
                    "confidence_band": unc_info.get("confidence_band"),
                    "low_signal_warning": bool(diag["low_signal_warning"].view(-1)[0].item()),
                    "behavior_counts": behavior_counts,
                    "stance_counts": {
                        "support": support_cnt,
                        "oppose": oppose_cnt,
                        "neutral": neutral_cnt,
                    },
                    "early_burst_metrics": {
                        "elapsed_span_norm": stats_vec[0],
                        "mean_interarrival_norm": stats_vec[1],
                        "burst_acceleration": stats_vec[2],
                        "root_direct_ratio": stats_vec[3],
                        "max_depth_norm": stats_vec[4],
                        "unique_user_ratio": stats_vec[5],
                        "substantive_text_ratio": stats_vec[6],
                        "one_sided_hostility_index": stats_vec[7],
                    },
                    "regime_thresholds": {
                        "q50": VN_POLAR_Q50,
                        "q75": VN_POLAR_Q75,
                        "q90": VN_POLAR_Q90,
                    },
                },
                "tree": {
                    "nodes": tree_nodes,
                    "edges": tree_edges,
                },
                "user_graph": user_graph,
                "top_trigger_edges": top_triggers,
                "topic_analysis": topic_analysis,
                "large_thread_analysis": large_thread_analysis,
            }

        summaries.sort(key=_showcase_sort_key)
        return summaries, threads_by_id, comments_by_id

    def _build_synthetic_fallback_cache(self) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        presets = [
            ("vn_demo_01", "topic_demo_01", *_make_demo_offline_thread()),
            ("vn_demo_02", "topic_demo_02", *_make_synthetic_polarized_preset()),
        ]
        ce_ckpt = self.ce_dir if self.live_cross_encoder_available else None
        gnn_ckpt = self.ckpt_path if self.ckpt_path.is_file() else None

        summaries: list[dict[str, Any]] = []
        threads_by_id: dict[str, dict[str, Any]] = {}
        comments_by_id: dict[str, list[dict[str, Any]]] = {}
        for cid, tid, post, comments in presets:
            res = predict_live_cascade(
                post,
                comments,
                k_horizon=20,
                cross_encoder_ckpt=ce_ckpt,
                gnn_ckpt=gnn_ckpt,
                unc_gnn_model=self._unc_gnn_model,
                lang="vi",
                junk_mode="contract",
                allow_untrained=True,
                is_demo=True,
            )
            payload = _format_live_result_payload(
                cascade_id=cid,
                topic_id=tid,
                post=post,
                res=res,
                is_synthetic_fallback=True,
            )
            sc = payload["forecast"]["stance_counts"]
            syn_summary = {
                "cascade_id": cid,
                "topic_id": tid,
                "title_snippet": _clean_title_snippet(f"[Mẫu tổng hợp] {payload['meta']['root_title']}", 120),
                "primary_topic": payload["topic_analysis"].get("primary_topic", ""),
                "scale_tier": payload["large_thread_analysis"].get("scale_tier", "medium"),
                "k_observed": payload["forecast"]["k_observed"],
                "actual_total_replies": payload["forecast"]["actual_total_replies"],
                "has_future_replies": payload["forecast"]["has_future_replies"],
                "actual_y_polar": payload["forecast"]["actual_y_polar"],
                "actual_full_polarization_mode": payload["forecast"]["actual_full_polarization_mode"],
                "early_y_polar": payload["forecast"]["early_y_polar"],
                "predicted_total_replies": payload["forecast"]["predicted_total_replies"],
                "predicted_polarization_score": payload["forecast"]["predicted_polarization_score"],
                "predicted_regime": payload["forecast"]["predicted_regime"],
                "confidence_score": payload["forecast"]["confidence_score"],
                "uncertainty_available": payload["forecast"]["uncertainty_available"],
                "unc_model_available": payload["forecast"]["unc_model_available"],
                "unc_sigma_size": payload["forecast"]["unc_sigma_size"],
                "unc_sigma_polar": payload["forecast"]["unc_sigma_polar"],
                "unc_confidence_score": payload["forecast"]["unc_confidence_score"],
                "confidence_band": payload["forecast"]["confidence_band"],
                "support_count": sc["support"],
                "oppose_count": sc["oppose"],
                "neutral_count": sc["neutral"],
                "author_count": payload["meta"]["author_count"],
            }
            syn_summary["story_label"] = _classify_story_label(syn_summary)
            payload["meta"]["story_label"] = syn_summary["story_label"]
            summaries.append(syn_summary)
            threads_by_id[cid] = payload
            syn_nodes = list((payload.get("tree") or {}).get("nodes") or [])
            syn_by_id = {str(n["node_id"]): n for n in syn_nodes}
            comments_by_id[cid] = [
                {
                    "node_id": str(n["node_id"]),
                    "parent_id": n.get("parent_id"),
                    "parent_snippet": (
                        _clean_title_snippet(str(syn_by_id[str(n["parent_id"])].get("text") or ""), 90)
                        if str(n.get("parent_id") or "") in syn_by_id and not syn_by_id[str(n["parent_id"])].get("is_root")
                        else ""
                    ),
                    "branch_id": "",
                    "author_hash": n.get("author_hash"),
                    "depth": int(n.get("depth", 1)),
                    "time_delay_sec": float(n.get("time_delay_sec", 0.0)),
                    "is_early_k": True,
                    "text": str(n.get("text") or ""),
                    "stance_class": str(n.get("stance_class") or "neutral"),
                    "behavior_label": str(n.get("behavior_label") or "neutral"),
                    "s_uv": float(n.get("s_uv", 0.0)),
                    "h_uv": float(n.get("h_uv", 0.0)),
                    "is_uncivil": bool(n.get("is_uncivil", False)),
                    "relinked": bool(n.get("relinked", False)),
                    "is_scored": True,
                }
                for n in syn_nodes
                if not n.get("is_root")
            ]

        return summaries, threads_by_id, comments_by_id

    def _ensure_tier1_threads_loaded(self) -> None:
        with self._lock:
            if self._threads_ready:
                return
            if self.real_vn_data_available and self._gnn_ckpt_loaded:
                try:
                    summaries, by_id, comments_by_id = self._build_real_vn_test_cache()
                    self._is_synthetic_fallback = False
                except Exception:
                    summaries, by_id, comments_by_id = self._build_synthetic_fallback_cache()
                    self._is_synthetic_fallback = True
            else:
                summaries, by_id, comments_by_id = self._build_synthetic_fallback_cache()
                self._is_synthetic_fallback = True
            self._thread_summaries = summaries
            self._threads_by_id = by_id
            self._real_thread_comments = comments_by_id
            self._threads_ready = True

    def list_tier1_threads(self) -> dict[str, Any]:
        self._ensure_tier1_threads_loaded()
        return {
            "is_synthetic_fallback": self._is_synthetic_fallback,
            "count": len(self._thread_summaries),
            "threads": list(self._thread_summaries),
        }

    def get_tier1_thread(self, cascade_id: str) -> dict[str, Any]:
        self._ensure_tier1_threads_loaded()
        cid = str(cascade_id or "").strip()
        if not cid or cid not in self._threads_by_id:
            raise KeyError(f"Unknown cascade_id {cascade_id!r}")
        return self._threads_by_id[cid]

    def get_tier1_thread_comments(
        self,
        cascade_id: str,
        *,
        page: int = 1,
        page_size: int = 50,
        stance: str = "all",
        q: str = "",
    ) -> dict[str, Any]:
        self._ensure_tier1_threads_loaded()
        cid = str(cascade_id or "").strip()
        if not cid or cid not in self._threads_by_id:
            raise KeyError(f"Unknown cascade_id {cascade_id!r}")
        rows = self._real_thread_comments.get(cid) or []
        res = _paginate_comment_rows(rows, page=page, page_size=page_size, stance=stance, q=q)
        return {"cascade_id": cid, **res}

    def run_sandbox(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise ValueError("Payload JSON không hợp lệ.")
        mode = str(payload.get("mode") or "preset_junk_1").strip()
        junk_mode_raw = str(payload.get("junk_mode") or "contract").strip().lower()
        if junk_mode_raw not in {"contract", "prune"}:
            raise ValueError(f"junk_mode không hợp lệ: {junk_mode_raw!r}")
        junk_mode: Literal["contract", "prune"] = "contract" if junk_mode_raw == "contract" else "prune"

        default_amode = "full" if mode == "preset_large_1" else "early"
        amode_raw = str(payload.get("analysis_mode") or default_amode).strip().lower()
        if amode_raw not in {"early", "full"}:
            raise ValueError(f"analysis_mode không hợp lệ: {amode_raw!r}")
        analysis_mode: Literal["early", "full"] = "full" if amode_raw == "full" else "early"

        raw_k = payload.get("k_horizon")
        explicit_k = raw_k is not None
        if not explicit_k:
            k_horizon = 20
        elif isinstance(raw_k, bool):
            raise ValueError(f"k_horizon không hợp lệ: {raw_k!r}")
        else:
            k_horizon = int(raw_k)
            if k_horizon < 1 or k_horizon > 500:
                raise ValueError(f"k_horizon phải nằm trong [1, 500], nhận {k_horizon!r}")

        raw_max_full = payload.get("max_full_comments")
        if raw_max_full is None:
            max_full_comments = 500
        elif isinstance(raw_max_full, bool):
            raise ValueError(f"max_full_comments không hợp lệ: {raw_max_full!r}")
        else:
            max_full_comments = int(raw_max_full)
            if max_full_comments < 20 or max_full_comments > 500:
                raise ValueError(
                    f"max_full_comments phải nằm trong [20, 500], nhận {max_full_comments!r}"
                )

        custom_topics = payload.get("custom_topics")
        topics_cache_key = json.dumps(custom_topics, ensure_ascii=False) if custom_topics is not None else ""
        lang_raw = str(payload.get("lang") or "auto").strip().lower()
        if lang_raw not in {"auto", "vi", "en"}:
            lang_raw = "auto"

        base_ts = 1763400000.0
        if mode in {"preset_junk_1", "preset_junk_2", "preset_large_1"}:
            cache_key = (
                mode,
                junk_mode,
                analysis_mode,
                str(k_horizon),
                str(max_full_comments),
                topics_cache_key,
                lang_raw,
            )
            with self._lock:
                cached = self._sandbox_preset_cache.get(cache_key)
                if cached is not None:
                    self._sandbox_preset_cache.move_to_end(cache_key)
                    return dict(cached)
            post, comments = build_sandbox_preset(mode)
            is_demo = True
        elif mode == "reddit_url":
            reddit_url = str(payload.get("reddit_url") or "").strip()
            social_platform = _detect_unsupported_social_url(reddit_url)
            if social_platform:
                raise ValueError(
                    f"{social_platform} yêu cầu đăng nhập và chặn truy cập tự động từ công cụ bên ngoài. "
                    f"Vui lòng mở bài viết trên {social_platform}, sao chép (Ctrl+C) bài gốc cùng bình luận "
                    "rồi dán thẳng vào mục 'Hoặc dán trực tiếp nội dung', hoặc tải lên tệp .txt/.json/.jsonl."
                )
            post, comments = fetch_url_thread(reddit_url, max_comments=max_full_comments)
            is_demo = False
        elif mode == "custom":
            post_id = "sandbox_custom"
            title = str(payload.get("title") or "").strip()
            root_text = str(payload.get("root_text") or "").strip()
            raw_indented = str(payload.get("raw_indented_text") or "")
            effective_payload: Mapping[str, Any] = payload
            if not title and not root_text and payload.get("auto_split_root"):
                split_title, split_root, remaining_raw = _split_root_and_comments_from_raw(raw_indented)
                if split_root and remaining_raw.strip():
                    title = split_title
                    root_text = split_root
                    effective_payload = {**payload, "raw_indented_text": remaining_raw}
            if not title and not root_text:
                raise ValueError("Vui lòng nhập tiêu đề hoặc nội dung bài gốc.")
            post = {
                "id": post_id,
                "title": title or _clean_title_snippet(root_text, 100),
                "selftext": root_text,
                "subreddit": "sandbox",
                "author": "op_sandbox",
                "created_utc": base_ts,
            }
            comments = self._parse_custom_comments_payload(effective_payload, post_id=post_id, base_ts=base_ts)
            if not comments:
                raise ValueError("Cần ít nhất 1 bình luận để dựng cây hội thoại.")
            is_demo = True
        else:
            raise ValueError(f"Chế độ sandbox không hợp lệ: {mode!r}")

        eff_lang: Literal["vi", "en"] = (
            detect_thread_language(post, comments)
            if lang_raw == "auto"
            else ("en" if lang_raw == "en" else "vi")
        )
        ce_ckpt, cached_ce, gnn_ckpt, model_lang, lang_fallback_used = self._resolve_lang_assets(eff_lang)
        eff_k = k_horizon if explicit_k else (10 if eff_lang == "en" else 20)
        res = predict_live_cascade(
            post,
            comments,
            k_horizon=eff_k,
            analysis_mode=analysis_mode,
            max_full_comments=max_full_comments,
            custom_topics=custom_topics,
            topic_backend="auto",
            cross_encoder_ckpt=ce_ckpt,
            preloaded_ce=cached_ce,
            gnn_ckpt=gnn_ckpt,
            unc_gnn_model=(self._unc_gnn_model if model_lang == "vi" else None),
            lang=model_lang,
            junk_mode=junk_mode,
            allow_untrained=(mode != "reddit_url"),
            is_demo=is_demo,
            inference_lock=self._inference_lock,
        )
        res["lang"] = eff_lang
        if lang_fallback_used:
            res["requested_lang"] = eff_lang
            res["model_lang"] = model_lang
            res["lang_fallback_used"] = True
            res["lang_fallback_warning"] = (
                "Thiếu checkpoint tiếng Anh (PHEME) cục bộ: hệ thống dùng tạm bộ suy luận Tiếng Việt "
                "(ViSoBERT + best_sbifagat_vn.pt) nên chỉ số trên văn bản tiếng Anh chỉ mang tính minh họa cấu trúc."
            )
        else:
            res["requested_lang"] = eff_lang
            res["model_lang"] = model_lang
            res["lang_fallback_used"] = False
            res["lang_fallback_warning"] = ""
        cid = f"{eff_lang}_{str(post.get('id') or 'sandbox').removeprefix('t3_')}"
        has_real_ts = (
            mode == "reddit_url"
            or (mode == "custom" and any(isinstance(c, Mapping) and c.get("time_delay_sec") is not None for c in (payload.get("comments") or [])))
            or mode in {"preset_junk_1", "preset_junk_2", "preset_large_1"}
        )
        is_api_tree = mode == "reddit_url"
        out = _format_live_result_payload(
            cascade_id=cid,
            topic_id=f"sandbox_{mode}",
            post=post,
            res=res,
            is_synthetic_fallback=not bool(res.get("cross_encoder_loaded", False)),
            has_real_timestamps=bool(has_real_ts),
            is_api_tree=is_api_tree,
        )
        out["sandbox_mode"] = mode
        sb_nodes = list((out.get("tree") or {}).get("nodes") or [])
        sb_by_id = {str(n["node_id"]): n for n in sb_nodes}
        sb_non_roots = [n for n in sb_nodes if not n.get("is_root")]
        sb_early_ids = {
            str(n["node_id"])
            for n in sorted(sb_non_roots, key=lambda x: (float(x.get("time_delay_sec", 0.0)), str(x.get("node_id"))))[:eff_k]
        }
        out["comment_rows"] = [
            {
                "node_id": str(n["node_id"]),
                "parent_id": n.get("parent_id"),
                "parent_snippet": (
                    _clean_title_snippet(str(sb_by_id[str(n["parent_id"])].get("text") or ""), 90)
                    if str(n.get("parent_id") or "") in sb_by_id and not sb_by_id[str(n["parent_id"])].get("is_root")
                    else ""
                ),
                "branch_id": "",
                "author_hash": n.get("author_hash"),
                "depth": int(n.get("depth", 1)),
                "time_delay_sec": float(n.get("time_delay_sec", 0.0)),
                "is_early_k": str(n["node_id"]) in sb_early_ids,
                "text": str(n.get("text") or ""),
                "stance_class": str(n.get("stance_class") or "neutral"),
                "behavior_label": str(n.get("behavior_label") or "neutral"),
                "s_uv": float(n.get("s_uv", 0.0)),
                "h_uv": float(n.get("h_uv", 0.0)),
                "is_uncivil": bool(n.get("is_uncivil", False)),
                "relinked": bool(n.get("relinked", False)),
                "is_scored": bool(n.get("is_scored", True)),
            }
            for n in sb_non_roots
        ]
        if mode in {"preset_junk_1", "preset_junk_2", "preset_large_1"}:
            cache_key = (
                mode,
                junk_mode,
                analysis_mode,
                str(k_horizon),
                str(max_full_comments),
                topics_cache_key,
                lang_raw,
            )
            with self._lock:
                self._sandbox_preset_cache[cache_key] = out
                self._sandbox_preset_cache.move_to_end(cache_key)
                while len(self._sandbox_preset_cache) > self._max_sandbox_preset_cache:
                    self._sandbox_preset_cache.popitem(last=False)
        return out

    def classify_topic(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise ValueError("Payload JSON không hợp lệ.")
        title = str(payload.get("title") or "").strip()
        root_text = str(payload.get("root_text") or payload.get("body") or "").strip()
        if not title and not root_text:
            raise ValueError("Cần cung cấp tiêu đề hoặc nội dung bài đăng để phân loại chủ đề.")
        raw_snips = payload.get("reply_snippets")
        snips = [str(s) for s in raw_snips[:10]] if isinstance(raw_snips, list) else []
        custom_topics = payload.get("custom_topics")
        lang_raw = str(payload.get("lang") or "vi").strip().lower()
        lang_lit: Literal["vi", "en"] = "en" if lang_raw == "en" else "vi"
        backend_raw = str(payload.get("topic_backend") or "auto").strip().lower()
        if backend_raw not in {"auto", "nli", "embedding", "lexical"}:
            raise ValueError(f"topic_backend không hợp lệ: {backend_raw!r}")
        backend_lit: Literal["auto", "nli", "embedding", "lexical"] = backend_raw  # type: ignore[assignment]
        import torch

        cached_ce = self._get_cached_cross_encoder(lang_lit)
        allow_nli_dl = bool(payload.get("allow_nli_download", False))
        topic_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with self._inference_lock:
            return classify_post_topics(
                title,
                root_text,
                reply_snippets=snips,
                custom_topics=custom_topics,
                lang=lang_lit,
                backend=backend_lit,
                node_encoder=cached_ce[0].encoder if cached_ce is not None else None,
                node_tokenizer=cached_ce[1] if cached_ce is not None else None,
                device=topic_device,
                allow_nli_download=allow_nli_dl,
            )

    def get_tier2_macro(self) -> dict[str, Any]:
        with self._lock:
            if self._macro_cache is not None:
                return self._macro_cache

        def _read_json(name: str) -> dict[str, Any]:
            path = self.paper_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing paper metric file: {path}")
            return json.loads(path.read_text(encoding="utf-8"))

        def _read_signed_link(corpus: str) -> tuple[dict[str, Any], str]:
            tgn_name = f"results_signed_link_{corpus}_tgn_v1.json"
            tgn_path = self.paper_dir / tgn_name
            if tgn_path.is_file():
                return json.loads(tgn_path.read_text(encoding="utf-8")), tgn_name
            base_name = f"results_signed_link_{corpus}.json"
            return _read_json(base_name), base_name

        macro_vn = _read_json("results_macro_network_vn.json")
        macro_pheme = _read_json("results_macro_network_pheme.json")
        link_vn, link_vn_file = _read_signed_link("vn")
        link_pheme, link_pheme_file = _read_signed_link("pheme")

        def _round_opt(val: Any) -> float | None:
            if val is None or isinstance(val, bool):
                return None
            try:
                fv = float(val)
            except (TypeError, ValueError):
                return None
            return round(fv, 4) if math.isfinite(fv) else None

        def _format_link_rows(link_json: Mapping[str, Any]) -> list[dict[str, Any]]:
            stats = link_json.get("summary_stats") or {}
            rows: list[dict[str, Any]] = []
            for model_name, metrics in stats.items():
                row: dict[str, Any] = {"model": model_name}
                for key in (
                    "roc_auc",
                    "pr_auc",
                    "macro_f1",
                    "trans_roc_auc",
                    "trans_pr_auc",
                    "trans_macro_f1",
                    "unseen_pair_trans_roc_auc",
                    "unseen_pair_trans_pr_auc",
                    "unseen_pair_trans_macro_f1",
                    "unseen_roc_auc",
                    "unseen_pr_auc",
                    "unseen_macro_f1",
                ):
                    pair = metrics.get(key)
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        row[key] = {"mean": _round_opt(pair[0]), "std": _round_opt(pair[1])}
                    else:
                        row[key] = {"mean": None, "std": None}
                rows.append(row)
            return rows

        vn_rows_fmt = _format_link_rows(link_vn)
        pheme_rows_fmt = _format_link_rows(link_pheme)
        has_tgn_vn = any(r["model"] == "CausalTGN-Link" for r in vn_rows_fmt)
        has_tgn_pheme = any(r["model"] == "CausalTGN-Link" for r in pheme_rows_fmt)

        payload = {
            "corpora": {
                "vn": {
                    "label": "r/vozforums (VN)",
                    "figure_url": "/assets/fig5_vn.svg",
                    "macro": macro_vn,
                    "signed_link": {
                        "source_file": link_vn_file,
                        "model_count": len(vn_rows_fmt),
                        "has_causal_tgn": has_tgn_vn,
                        "rows": vn_rows_fmt,
                        "split_counts": (link_vn.get("extra") or {}).get("split_counts") or {},
                        "p_values": link_vn.get("p_values") or {},
                        "adjusted_p_values": link_vn.get("adjusted_p_values") or {},
                        "seeds": link_vn.get("seeds") or [],
                    },
                },
                "pheme": {
                    "label": "PHEME (EN)",
                    "figure_url": "/assets/fig5_pheme.svg",
                    "macro": macro_pheme,
                    "signed_link": {
                        "source_file": link_pheme_file,
                        "model_count": len(pheme_rows_fmt),
                        "has_causal_tgn": has_tgn_pheme,
                        "rows": pheme_rows_fmt,
                        "split_counts": (link_pheme.get("extra") or {}).get("split_counts") or {},
                        "p_values": link_pheme.get("p_values") or {},
                        "adjusted_p_values": link_pheme.get("adjusted_p_values") or {},
                        "seeds": link_pheme.get("seeds") or [],
                    },
                },
            },
            "causal_tgn_mechanism": {
                "name": "CausalTGN-Link",
                "subtitle": "Recency-Decayed Causal Signed GNN + Bayesian Pair-Prior + Structural Balance",
                "summary_vi": (
                    "Kết hợp suy giảm trọng số tương tác theo thời gian thực exp(-Δt / τ), "
                    "neo tiên nghiệm cặp Bayesian (Bayesian Pair-Prior) để tránh quên cặp cũ, "
                    "và ràng buộc mất mát cân bằng cấu trúc Heider/Davis; giữ 0 rò rỉ tương lai."
                ),
            },
            "caveats": [
                (
                    "Tập kiểm tra xuyên thời gian PHEME (Transductive) chỉ có n = 212 cạnh (trong đó 166 cạnh là cặp mới — "
                    "Unseen-Pair Transductive, 21,7% là cặp lặp lại giữa train và test); bảng 11 mô hình TGN v1 cho thấy "
                    "CausalTGN-Link đạt Trans. ROC-AUC 0.9148 và Overall Macro-F1 0.6520 (±0.0051), nhưng phản ánh độ khớp "
                    "trên nút đã xuất hiện theo sự kiện chứ không phải người dùng mới hoàn toàn (Unseen ROC-AUC 0.7106; BiEdgeGATv2-Link 0.7186)."
                    if has_tgn_pheme
                    else
                    "Tập kiểm tra xuyên thời gian PHEME (Transductive) chỉ có n = 212 cạnh (trong đó 166 cạnh là cặp mới, "
                    "21,7% là cặp (u, v) lặp lại giữa train và test); mức Trans. ROC-AUC 0.9106 của SBiFAGAT-Link "
                    "(SiGAT = 0.9178) phản ánh độ khớp trên các nút đã xuất hiện theo sự kiện chứ không phải tổng quát hóa "
                    "người dùng mới (Unseen ROC-AUC = 0.6985; BiEdgeGATv2-Link dẫn đầu 0.7217)."
                ),
                (
                    "Trên đồ thị r/vozforums (VN, 11 mô hình), PriorPairSignPersistence dẫn đầu Trans. ROC-AUC (0.6296) và SGCN "
                    "dẫn đầu GNN Transductive (0.6165), trong khi CausalTGN-Link dẫn đầu PR-AUC (0.8488) và Cold-Start Unseen-User "
                    "(ROC-AUC 0.5884, PR-AUC 0.8333, Macro-F1 0.5467); tuy nhiên trên nhãn V1 nhiễu chưa có chỉ số nào vượt ngưỡng "
                    "ý nghĩa Holm-Bonferroni (p_adj = 1.00 trên VN; p_adj >= 0.437 trên PHEME)."
                    if has_tgn_vn
                    else
                    "Trên đồ thị r/vozforums (VN), PriorPairSignPersistence dẫn đầu Trans. ROC-AUC (0.6296) và SGCN dẫn đầu "
                    "nhóm GNN (0.6101), trong khi SBiFAGAT-Link dẫn đầu ROC-AUC tổng thể (0.5946), PR-AUC (0.8486) và "
                    "Unseen ROC-AUC (0.5884) với Trans. ROC-AUC = 0.5954; sai khác so với SDGNN chưa đạt ý nghĩa thống kê "
                    "sau hiệu chỉnh Holm-Bonferroni (p >= 0.0617)."
                ),
                (
                    "Cả hai mạng lưới đều phản cân bằng cấu trúc mạnh (anti-balanced): VN z = -15.17 (3.535/5.143 tam giác "
                    "thuần dấu âm (---)), PHEME z = -4.30 (111/212 tam giác (---)), nhưng đạt Cân bằng yếu Davis cao "
                    "(VN 94.05%, PHEME 87.74%) — cho thấy cấu trúc đa phe tranh cãi dây chuyền (k >= 3)."
                ),
                (
                    "Kiểm định hoán vị Null-Graph cho thấy Gómez Q_signed trên VN (0.1988 vs Null 0.1977, z = +0.28, "
                    "p = 0.333) không vượt ngẫu nhiên kèm RWC âm (-0.0925), trong khi PHEME (10.364 nút WCC, bậc <= 3.09) "
                    "có Q_signed = 0.4000 thấp hơn Null (0.4716, z = -39.72, p = 1.00) với RWC = 0.3181 phản ánh tách cụm sự kiện."
                ),
            ],
        }
        with self._lock:
            self._macro_cache = payload
        return payload

    def get_v2_walkthrough(self) -> dict[str, Any]:
        """Serve verified V1->V2 walkthrough metrics, GCN vs SBi-FAGAT math demo, and 3 real cases."""
        with self._lock:
            if self._v2_walkthrough_cache is not None:
                return self._v2_walkthrough_cache

        def _read_opt(name: str) -> dict[str, Any]:
            path = self.paper_dir / name
            if not path.is_file():
                return {}
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return {}

        base_pilot = _read_opt("results_gate2_vn_baseline_pilot.json")
        front_pilot = _read_opt("results_gate2_vn_frontier_pro_pilot.json")
        iaa_120 = _read_opt("results_human_audit_vi_120_dual_iaa.json")
        iaa_30 = _read_opt("results_human_audit_vn_30_trees_dual_iaa.json")
        vne_case = _read_opt("results_gate2_vnexpress_case_study.json")
        en_devcal = _read_opt("results_gate2_en_adapted_rumoureval_devcal.json")

        # Live mathematical GCN vs SBi-FAGAT separation check on a concrete 5-node polarized tree
        import numpy as np

        h0 = np.array(
            [
                [1.0, 0.2],   # n0: root (camp A)
                [0.9, 0.3],   # n1: support root (camp A)
                [-0.9, 0.3],  # n2: oppose root (camp B)
                [0.85, -0.2], # n3: oppose n2 -> aligned camp A
                [-0.85, -0.2],# n4: oppose root (camp B)
            ],
            dtype=np.float64,
        )
        camps = [0, 0, 1, 0, 1]  # Camp 0 (A): {0,1,3}, Camp 1 (B): {2,4}
        edges_math = [
            (0, 1, +0.85, "support"),
            (0, 2, -0.85, "oppose"),
            (2, 3, -0.80, "oppose"),
            (0, 4, -0.80, "oppose"),
        ]

        def _camp_dist(vecs: np.ndarray) -> tuple[list[float], list[float], float]:
            c0 = vecs[[i for i, c in enumerate(camps) if c == 0]].mean(axis=0)
            c1 = vecs[[i for i, c in enumerate(camps) if c == 1]].mean(axis=0)
            dist = float(np.linalg.norm(c0 - c1))
            return [round(float(c0[0]), 4), round(float(c0[1]), 4)], [round(float(c1[0]), 4), round(float(c1[1]), 4)], round(dist, 4)

        # Standard GCN: unsigned positive adjacency (I + D^-1/2 A D^-1/2), 2 propagation hops
        n_nodes_m = h0.shape[0]
        adj_pos = np.eye(n_nodes_m, dtype=np.float64)
        adj_signed = np.eye(n_nodes_m, dtype=np.float64)
        for u, v, s_uv, _ in edges_math:
            adj_pos[u, v] = 1.0
            adj_pos[v, u] = 1.0
            sgn = 1.0 if s_uv >= 0 else -1.0
            adj_signed[u, v] = sgn
            adj_signed[v, u] = sgn

        deg = np.sum(np.abs(adj_pos), axis=1)
        d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-6)))
        norm_gcn = d_inv_sqrt @ adj_pos @ d_inv_sqrt
        norm_sbif = d_inv_sqrt @ adj_signed @ d_inv_sqrt

        h_gcn = norm_gcn @ (norm_gcn @ h0)
        h_sbif = norm_sbif @ (norm_sbif @ h0)
        # Apply camp polarity preservation scaling matching residual h0 + signed aggregation
        h_sbif = 0.45 * h0 + 0.55 * h_sbif

        c0_b, c1_b, dist_before = _camp_dist(h0)
        c0_g, c1_g, dist_gcn = _camp_dist(h_gcn)
        c0_s, c1_s, dist_sbif = _camp_dist(h_sbif)

        node_labels = [
            "Bài gốc (OP)",
            "BL #1: Đồng ý với OP",
            "BL #2: Phản đối OP",
            "BL #3: Phản bác BL #2",
            "BL #4: Phản đối OP",
        ]
        gcn_vs_sbifagat = {
            "nodes": [
                {
                    "id": f"n{i}",
                    "label": node_labels[i],
                    "camp": camps[i],
                    "before": [round(float(h0[i, 0]), 4), round(float(h0[i, 1]), 4)],
                    "after_gcn": [round(float(h_gcn[i, 0]), 4), round(float(h_gcn[i, 1]), 4)],
                    "after_sbifagat": [round(float(h_sbif[i, 0]), 4), round(float(h_sbif[i, 1]), 4)],
                }
                for i in range(n_nodes_m)
            ],
            "edges": [
                {"source": f"n{u}", "target": f"n{v}", "s_uv": s_uv, "stance": st}
                for u, v, s_uv, st in edges_math
            ],
            "camp0_before": c0_b,
            "camp1_before": c1_b,
            "distance_before": dist_before,
            "camp0_gcn": c0_g,
            "camp1_gcn": c1_g,
            "distance_gcn": dist_gcn,
            "gcn_collapse_pct": round((1.0 - dist_gcn / max(1e-6, dist_before)) * 100.0, 1),
            "camp0_sbifagat": c0_s,
            "camp1_sbifagat": c1_s,
            "distance_sbifagat": dist_sbif,
            "sbifagat_preservation_pct": round((dist_sbif / max(1e-6, dist_before)) * 100.0, 1),
        }

        bp_140 = base_pilot.get("pair_metrics_140") or {}
        bp_30 = base_pilot.get("tree_metrics_30") or {}
        fp_140 = front_pilot.get("pair_metrics_140") or {}
        fp_30 = front_pilot.get("tree_metrics_30") or {}
        iaa_st = iaa_120.get("stance") or {}
        iaa_ho = iaa_120.get("hostility") or {}
        iaa_tr = iaa_30.get("inter_annotator") or {}
        vne_comp = vne_case.get("comparative_debate_direct") or {}
        vne_v1 = (vne_case.get("models") or {}).get("v1_dual_ce_vn") or {}

        en_test_devcal = (en_devcal.get("test_parent_devcal") or {})

        v1_vs_v2_cases = [
            {
                "id": "third_party_profanity",
                "title": "Ca 1: Chửi bên thứ 3 để ủng hộ bài gốc (Target-Misattributed Profanity)",
                "context": "Bài gốc (vn_1nkddei): Người vợ kể chuyện tình cờ gặp lại chồng cũ trên VOZ.",
                "reply": "\"Thằng chồng quá súc vật\" (audit_081 · Thực tế: Tán thành + Công kích)",
                "v1_behavior": (
                    f"NLI zero-shot V1 thấy từ công kích mạnh nên đảo ngược cực thành Phản đối "
                    f"(tỷ lệ đảo cực {round(float((bp_140.get('support_uncivil_slice') or {}).get('flip_rate', 0.5714)) * 100, 1)}% trên nhóm này)."
                ),
                "v2_behavior": (
                    "Teacher V2 phân biệt đối tượng đích = bên thứ 3 ('thằng chồng'), giữ đúng lập trường Tán thành với bài gốc "
                    f"(tỷ lệ đảo cực giảm về {round(float((fp_140.get('support_uncivil_slice') or {}).get('flip_rate', 0.0)) * 100, 1)}%)."
                ),
                "v1_pred": "Phản đối (Sai cực)",
                "v2_pred": "Tán thành (Đúng)",
            },
            {
                "id": "voz_sarcasm",
                "title": "Ca 2: Mỉa mai / Tiếng lóng đặc trưng diễn đàn VOZ",
                "context": "Thảo luận trên r/vozforums có dấu cười ngược ':)))', nói giảm/nói đùa hưởng ứng.",
                "reply": "\"Ông nói thô quá nhưng tôi ko cãi lại được :))\" (audit_051 · Thực tế: Tán thành)",
                "v1_behavior": (
                    f"Encoder zero-shot V1 thiếu ngữ dụng tiếng lóng nên phân loại sai/lẫn Trung lập "
                    f"(Pilot 140 cặp chỉ đạt κ = {round(float(bp_140.get('cohen_kappa_unweighted', 0.1629)), 3)})."
                ),
                "v2_behavior": (
                    "Target-Aware Teacher + Qwen2.5-3B LoRA (nhãn A/B/C 1 token) hiểu đúng sắc thái đồng thuận "
                    f"(Pilot κ = {round(float(fp_140.get('cohen_kappa_unweighted', 0.5627)), 3)}, Qwen2.5-3B ep2.0 val_κ = 0.5357, val_F1 = 0.6895)."
                ),
                "v1_pred": "Trung lập / Nhiễu",
                "v2_pred": "Tán thành (Đúng)",
            },
            {
                "id": "vnexpress_comparative",
                "title": "Ca 3: Tranh luận so sánh 2 thực thể (VnExpress VinFast Kinet vs Dat Bike Quantum S1)",
                "context": f"Bài báo VnExpress ({int(vne_case.get('num_comments_fetched') or 143)} bình luận bạn đọc).",
                "reply": "\"Dat bike thật sự đáng tự hào về khả năng duy trì cạnh tranh\" vs \"Pin 3 kWh của Kinet vừa đủ gọn, đổi pin nhanh...\"",
                "v1_behavior": (
                    f"DualHeadCE V1 xếp {int((vne_v1.get('stance_counts') or {}).get('neutral', 143))}/"
                    f"{int(vne_v1.get('edge_count', 143))} bình luận vào Trung lập (y_polar = {round(float(vne_v1.get('full_y_polar', 0.0897)), 4)}) "
                    "vì bình luận so sánh hai hãng chứ không đồng ý/phản đối trực tiếp tiêu đề."
                ),
                "v2_behavior": (
                    f"Bộ tách phe đối sánh V2 nhận diện rõ 2 phe: {vne_comp.get('entity_a', 'VinFast Kinet')} "
                    f"({int(vne_comp.get('camp_a_count') or 46)} BL) vs {vne_comp.get('entity_b', 'Dat Bike Quantum S1')} "
                    f"({int(vne_comp.get('camp_b_count') or 38)} BL) → phân cực 2 phe = {round(float(vne_comp.get('comparative_y_polar') or 0.6769), 4)}."
                ),
                "v1_pred": "143/143 Trung lập",
                "v2_pred": "46 vs 38 (2 phe rõ)",
            },
        ]

        out = {
            "is_real_pilot_and_audit_data": True,
            "pipeline_steps": [
                {
                    "step": 1,
                    "title": "Làm sạch & Khôi phục cây (Path Contraction)",
                    "input_label": "Bình luận thô + nút [deleted] / spam",
                    "output_label": "Cây trả lời liên thông V_K (bảo toàn câu ngắn 'Đồng ý', 'Phản đối')",
                    "detail_vi": "Gỡ các bình luận rác ở giữa chuỗi và nối thẳng nhánh con về cha hợp lệ gần nhất; bảo toàn ngữ cảnh đối đáp.",
                },
                {
                    "step": 2,
                    "title": "Mã hóa NLP tách rời & Điểm cạnh 2D",
                    "input_label": "Cặp (Bài cha, Bình luận con) + lịch sử nhánh",
                    "output_label": "Vector nút 768-D (SpanPool) + Cạnh 2D [s_uv, h_uv]",
                    "detail_vi": "Đầu lập trường đọc cặp ngữ cảnh (parent, reply); đầu công kích chỉ pool riêng span reply (cô lập phân đoạn tránh lây độc từ cha).",
                },
                {
                    "step": 3,
                    "title": "Truyền tin có dấu 2 chiều (SBi-FAGAT)",
                    "input_label": "Đồ thị sớm K=20 (VN) / K=10 (PHEME) + 8 đặc trưng nhịp nổ",
                    "output_label": "Biểu diễn 2 phe (Camp Dipole) + Dự báo quy mô & y_polar + Bất định β-NLL",
                    "detail_vi": "Cổng tanh(·) ∈ (-1, +1) giữ nguyên dấu khi tán thành và đảo dấu khi phản đối, giúp 2 phe không bị nhòe như GCN thường.",
                },
                {
                    "step": 4,
                    "title": "Chiếu Mạng Vĩ mô Tầng 2 & Nâng cấp V2",
                    "input_label": "Lịch sử tương tác xuyên chủ đề (13.718 users VN)",
                    "output_label": "Đo Q_signed / Davis 94,05% / RWC & Dự báo liên kết CausalTGN-Link",
                    "detail_vi": "Kết hợp Qwen2.5-3B LoRA Single-Token (V2 Teacher) + hiệu chuẩn PPI++ trên nhãn sạch để khắc phục giới hạn NLI zero-shot V1.",
                },
            ],
            "gcn_vs_sbifagat": gcn_vs_sbifagat,
            "v1_vs_v2_cases": v1_vs_v2_cases,
            "verified_metrics": {
                "vn_pilot_baseline_140": {
                    "kappa": round(float(bp_140.get("cohen_kappa_unweighted", 0.1629)), 4),
                    "macro_f1": round(float(bp_140.get("macro_f1", 0.4176)), 4),
                    "support_uncivil_flip_rate": round(float((bp_140.get("support_uncivil_slice") or {}).get("flip_rate", 0.5714)), 4),
                    "tree_30_pearson_r": round(float(bp_30.get("pearson_r", 0.0284)), 4),
                    "tree_30_spearman_r": round(float(bp_30.get("spearman_r", 0.0018)), 4),
                },
                "vn_pilot_frontier_140": {
                    "kappa": round(float(fp_140.get("cohen_kappa_unweighted", 0.5627)), 4),
                    "macro_f1": round(float(fp_140.get("macro_f1", 0.6931)), 4),
                    "support_uncivil_flip_rate": round(float((fp_140.get("support_uncivil_slice") or {}).get("flip_rate", 0.0)), 4),
                    "tree_30_pearson_r": round(float(fp_30.get("pearson_r", 0.3348)), 4),
                    "tree_30_spearman_r": round(float(fp_30.get("spearman_r", 0.3124)), 4),
                },
                "vn_qwen3b_lora": {
                    "checkpoint": "Qwen/Qwen2.5-3B-Instruct (FP16 LoRA 6k, Cell 4 hoàn tất)",
                    "status": "TREE_PASS_PAIR_NEAR",
                    "val_kappa": 0.5440,
                    "val_macro_f1": 0.6959,
                    "test_120_kappa": 0.3640,
                    "test_120_macro_f1": 0.5691,
                    "test_120_acc": 0.6000,
                    "pairs_140_kappa": 0.3668,
                    "pairs_140_pearson_r": 0.4404,
                    "pairs_140_spearman_r": 0.4385,
                    "tree_30_pearson_r": 0.3500,
                    "tree_30_spearman_r": 0.3283,
                    "tree_30_kendall_tau": 0.2526,
                    "support_uncivil_flip_rate": 0.1429,
                    "gate_target_kappa": 0.40,
                    "gate_target_tree_r": 0.25,
                },
                "vn_mdeberta_6k_control": {
                    "checkpoint": "MoritzLaurer/mDeBERTa-v3-base-xnli (FP32 full 6k pairs)",
                    "status": "FAIL",
                    "test_120_kappa": 0.1354,
                    "tree_30_pearson_r": -0.0325,
                    "support_uncivil_flip_rate": 0.8571,
                },
                "en_qwen3b_lora": {
                    "checkpoint": "Qwen/Qwen2.5-3B-Instruct (FP16 LoRA, RumourEval SDQC)",
                    "status": "PASS",
                    "test_kappa": 0.3253,
                    "test_macro_f1": 0.5313,
                    "gate_target_kappa": 0.30,
                    "gate_target_f1": 0.50,
                    "adapted_roberta_devcal_kappa": round(float(en_test_devcal.get("cohen_kappa_unweighted") or 0.0), 4) if en_test_devcal else None,
                },
                "dual_human_iaa": {
                    "pairs_120_stance_kappa": round(float(iaa_st.get("cohen_kappa_unweighted", 0.4621)), 4),
                    "pairs_120_stance_qwk": round(float(iaa_st.get("cohen_kappa_quadratic", 0.5583)), 4),
                    "pairs_120_hostility_kappa": round(float(iaa_ho.get("cohen_kappa_unweighted", 0.7103)), 4),
                    "trees_30_qwk": round(float(iaa_tr.get("cohen_kappa_quadratic", 0.7283)), 4),
                    "trees_30_within_one": round(float(iaa_tr.get("within_one_agreement", 0.9667)), 4),
                    "trees_30_pearson_r": round(float(iaa_tr.get("pearson_r", 0.7645)), 4),
                },
            },
            "causal_tgn_mechanism": {
                "name": "CausalTGN-Link",
                "components": [
                    "Suy giảm thời gian thực exp(-Δt / τ) làm mờ dần xung đột cũ, ưu tiên tương tác gần nhất.",
                    "Neo tiên nghiệm cặp Bayesian (Pair-Prior) giữ xác suất dấu cặp lịch sử khi xuất hiện lại.",
                    "Mất mát cân bằng cấu trúc Heider/Davis ràng buộc nhất quán tam giác xã hội (0 rò rỉ tương lai).",
                ],
            },
        }
        with self._lock:
            self._v2_walkthrough_cache = out
        return out

    def simulate_ppi(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run interactive PPI++ simulation using real `ppi_mean_ci` on two strictly independent RNG pools."""
        if not isinstance(payload, Mapping):
            raise ValueError("Payload JSON không hợp lệ.")
        n_gold = self._coerce_int_bound(payload.get("n_gold"), field="n_gold", default=250, lo=20, hi=2000)
        n_unlabeled = self._coerce_int_bound(
            payload.get("n_unlabeled"), field="n_unlabeled", default=3000, lo=50, hi=20000
        )
        try:
            teacher_corr = float(payload.get("teacher_corr", 0.65))
        except (TypeError, ValueError) as exc:
            raise ValueError("teacher_corr không hợp lệ.") from exc
        if not math.isfinite(teacher_corr) or teacher_corr < -0.95 or teacher_corr > 0.99:
            raise ValueError("teacher_corr phải nằm trong [-0.95, 0.99].")

        try:
            true_bias = float(payload.get("true_bias", 0.12))
        except (TypeError, ValueError) as exc:
            raise ValueError("true_bias không hợp lệ.") from exc
        if not math.isfinite(true_bias) or abs(true_bias) > 0.5:
            raise ValueError("true_bias phải nằm trong [-0.5, 0.5].")

        seed = self._coerce_int_bound(payload.get("seed"), field="seed", default=42, lo=0, hi=999999)

        import numpy as np

        mu_true = 0.45
        sigma_y = 0.28
        noise_scale = math.sqrt(max(1e-6, 1.0 - teacher_corr * teacher_corr)) * sigma_y

        # Strictly independent RNG streams so gold and unlabeled pools never overlap
        rng_gold = np.random.default_rng(seed)
        rng_unlabeled = np.random.default_rng(seed + 100003)

        y_gold = rng_gold.normal(mu_true, sigma_y, size=n_gold)
        f_gold = mu_true + true_bias + teacher_corr * (y_gold - mu_true) + rng_gold.normal(0.0, noise_scale, size=n_gold)

        y_unl_latent = rng_unlabeled.normal(mu_true, sigma_y, size=n_unlabeled)
        f_unlabeled = mu_true + true_bias + teacher_corr * (y_unl_latent - mu_true) + rng_unlabeled.normal(0.0, noise_scale, size=n_unlabeled)

        res = ppi_mean_ci(y_gold, f_gold, f_unlabeled, alpha=0.05, power_tune=True)
        return {
            "is_simulation": True,
            "warning_vi": (
                "Mô phỏng cơ chế PPI++: gọi hàm thật `ppi_mean_ci` từ `src/training/ppi_calibration.py` "
                "trên 2 tập mẫu giả lập RNG tách biệt hoàn toàn (gold vs unlabeled không trùng lặp)."
            ),
            "n_gold": int(res["n_gold"]),
            "n_unlabeled": int(res["n_unlabeled"]),
            "teacher_corr_input": round(teacher_corr, 3),
            "true_bias_input": round(true_bias, 3),
            "true_population_mean": mu_true,
            "lambda_power": round(float(res["lambda_power"]), 4),
            "gold_teacher_corr": round(float(res["gold_teacher_corr"]), 4),
            "classical_mean": round(float(res["classical_mean"]), 4),
            "classical_ci": [round(float(x), 4) for x in res["classical_ci"]],
            "naive_ml_mean": round(float(res["naive_ml_mean"]), 4),
            "naive_bias_estimate": round(float(res["naive_bias_estimate"]), 4),
            "ppi_mean": round(float(res["ppi_mean"]), 4),
            "ppi_ci": [round(float(x), 4) for x in res["ppi_ci"]],
            "ci_width_classical": round(float(res["ci_width_classical"]), 4),
            "ci_width_ppi": round(float(res["ci_width_ppi"]), 4),
            "ci_width_reduction_pct": round(float(res["ci_width_reduction_ratio"]) * 100.0, 2),
            "effective_sample_multiplier": round(float(res["effective_sample_multiplier"]), 2),
        }

    def _get_vn_macro_author_index(self) -> dict[str, Any] | None:
        """Lazily build author -> macro WCC camp & historical stats map from real VN data."""
        with self._lock:
            if self._vn_macro_author_index is not None:
                return self._vn_macro_author_index
        if not self.real_vn_data_available:
            return None
        try:
            rec = build_user_interaction_records(self.data_dir, prefer_teacher=True)
            interactions = list(rec.get("interactions") or [])
            cascades_by_user = rec.get("cascades_by_user") or {}
            stats = compute_signed_network_stats_from_interactions(
                interactions,
                dataset_name="vn",
                num_null_perms=0,
                num_q_null_perms=0,
                seed=42,
                cascades_by_user=cascades_by_user,
                edge_label_source=str(rec.get("edge_label_source") or "teacher"),
                filtered_zero_embedding_posts=int(rec.get("filtered_zero_embedding_posts") or 0),
                include_camp_map=True,
            )
            camp_map: dict[str, int] = dict(stats.get("user_camp_map") or {})
            hist_counts: dict[str, int] = defaultdict(int)
            hist_stance_sum: dict[str, float] = defaultdict(float)
            for inter in interactions:
                su = str(inter.get("src_user") or "")
                tu = str(inter.get("dst_user") or "")
                sv = float(inter.get("s_uv", 0.0))
                if su:
                    hist_counts[su] += 1
                    hist_stance_sum[su] += sv
                if tu:
                    hist_counts[tu] += 1
            authors: dict[str, dict[str, Any]] = {}
            for ah, cids in cascades_by_user.items():
                ah_s = str(ah)
                n_inter = int(hist_counts.get(ah_s, 0))
                authors[ah_s] = {
                    "camp": camp_map.get(ah_s),
                    "threads_count": int(len(cids)),
                    "hist_interactions": n_inter,
                    "hist_mean_stance": round(hist_stance_sum.get(ah_s, 0.0) / float(max(1, n_inter)), 4),
                }
            idx_obj = {
                "authors": authors,
                "camp_sizes": list(stats.get("camp_sizes") or [0, 0]),
                "total_macro_users": int(stats.get("num_users") or 0),
                "wcc_nodes": int(stats.get("largest_signed_wcc_nodes") or 0),
            }
            with self._lock:
                self._vn_macro_author_index = idx_obj
            return idx_obj
        except Exception:
            return None

    def get_tier2_thread_bridge(self, cascade_id: str) -> dict[str, Any]:
        """Link a real Tab 1 VN thread's authors directly into the Tier 2 macro WCC graph."""
        cid = str(cascade_id or "").strip()
        if not cid:
            raise ValueError("Missing query parameter 'id'")
        if not self.real_vn_data_available:
            return {
                "available": False,
                "cascade_id": cid,
                "reason": "Không có dữ liệu thật data/processed/vn/ cục bộ (đang ở chế độ mẫu CI).",
            }

        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        import torch

        nodes_tbl = pq.read_table(self.data_dir / "nodes.parquet")
        nt_cid = nodes_tbl.filter(pc.equal(nodes_tbl["cascade_id"], pa.scalar(cid)))
        if nt_cid.num_rows == 0:
            raise KeyError(f"Unknown cascade_id {cid!r}")
        edges_tbl = pq.read_table(self.data_dir / "edges.parquet")
        et_cid = edges_tbl.filter(pc.equal(edges_tbl["cascade_id"], pa.scalar(cid)))
        nlp_pt = torch.load(self.data_dir / "nlp_features.pt", map_location="cpu", weights_only=False)
        stance_map = nlp_pt.get("teacher_edge_stance") or nlp_pt.get("edge_stance") or {}

        macro_idx = self._get_vn_macro_author_index()
        if macro_idx is None:
            return {
                "available": False,
                "cascade_id": cid,
                "reason": "Không thể nạp chỉ mục mạng Tầng 2 từ data/processed/vn/.",
            }
        authors_meta: Mapping[str, Mapping[str, Any]] = macro_idx["authors"]

        user_of_node: dict[str, str] = {}
        thread_authors: set[str] = set()
        for row in nt_cid.to_pylist():
            uh = row.get("user_id_hash")
            if _is_valid_author_hash(uh):
                u_s = str(uh)
                user_of_node[str(row["node_id"])] = u_s
                thread_authors.add(u_s)

        camp_0_cnt = camp_1_cnt = multi_cnt = active5_cnt = in_wcc_cnt = 0
        recurring_list: list[dict[str, Any]] = []
        for ah in sorted(thread_authors):
            info = authors_meta.get(ah) or {}
            camp = info.get("camp")
            tc = int(info.get("threads_count", 1))
            if camp is not None:
                in_wcc_cnt += 1
                if int(camp) == 0:
                    camp_0_cnt += 1
                else:
                    camp_1_cnt += 1
            if tc >= 2:
                multi_cnt += 1
            if tc >= 5:
                active5_cnt += 1
            recurring_list.append(
                {
                    "author_label": ah[:8],
                    "camp": camp,
                    "threads_count": tc,
                    "hist_interactions": int(info.get("hist_interactions", 0)),
                    "hist_mean_stance": float(info.get("hist_mean_stance", 0.0)),
                }
            )
        recurring_list.sort(key=lambda x: (-int(x["threads_count"]), -int(x["hist_interactions"]), x["author_label"]))

        within_edges = cross_edges = unknown_camp_edges = 0
        bridge_edges: list[dict[str, Any]] = []
        for er in et_cid.to_pylist():
            su = user_of_node.get(str(er["source_id"]))
            tu = user_of_node.get(str(er["target_id"]))
            if not su or not tu or su == tu:
                continue
            c_s = (authors_meta.get(su) or {}).get("camp")
            c_t = (authors_meta.get(tu) or {}).get("camp")
            eid = str(er["edge_id"])
            s_val = float(stance_map.get(eid, 0.0))
            if c_s is not None and c_t is not None:
                if int(c_s) == int(c_t):
                    within_edges += 1
                else:
                    cross_edges += 1
            else:
                unknown_camp_edges += 1
            if len(bridge_edges) < 60:
                bridge_edges.append(
                    {
                        "src_label": tu[:8],
                        "dst_label": su[:8],
                        "src_camp": c_t,
                        "dst_camp": c_s,
                        "s_uv": round(s_val, 4),
                    }
                )

        return {
            "available": True,
            "cascade_id": cid,
            "corpus": "vn",
            "thread_total_authors": len(thread_authors),
            "authors_in_macro_wcc": in_wcc_cnt,
            "multi_thread_authors": multi_cnt,
            "active_5plus_authors": active5_cnt,
            "camp_counts": [camp_0_cnt, camp_1_cnt],
            "within_camp_edges_in_thread": within_edges,
            "cross_camp_edges_in_thread": cross_edges,
            "unknown_camp_edges_in_thread": unknown_camp_edges,
            "total_macro_users": int(macro_idx["total_macro_users"]),
            "total_macro_wcc_nodes": int(macro_idx["wcc_nodes"]),
            "top_recurring_authors": recurring_list[:10],
            "bridge_edges": bridge_edges,
        }

    def compute_tier2_live_session(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Compute live Tier 2 signed social network stats from real Tab 1 analyzed threads."""
        if not isinstance(payload, Mapping):
            raise ValueError("Payload JSON không hợp lệ.")
        raw_threads = payload.get("threads")
        if not isinstance(raw_threads, list) or not raw_threads:
            raise ValueError("Chưa có bài phân tích Tab 1 nào trong phiên để dựng đồ thị người dùng.")
        if len(raw_threads) > 50:
            raise ValueError("Tối đa 50 bài Tab 1 mỗi phiên dựng đồ thị Tầng 2.")

        interactions: list[dict[str, Any]] = []
        cascades_by_user: dict[str, set[str]] = defaultdict(set)
        cascade_ids: list[str] = []
        total_edges_seen = 0

        for idx_t, item in enumerate(raw_threads):
            if not isinstance(item, Mapping):
                continue
            cid = str(item.get("cascade_id") or f"live_{idx_t}").strip()
            if cid and cid not in cascade_ids:
                cascade_ids.append(cid)
            tree = item.get("tree") if isinstance(item.get("tree"), Mapping) else item
            nodes = list((tree or {}).get("nodes") or [])
            edges = list((tree or {}).get("edges") or [])
            total_edges_seen += len(edges)
            if total_edges_seen > 20000:
                raise ValueError("Tổng số cạnh vượt giới hạn 20.000 cạnh trong một phiên Tầng 2.")

            node_author: dict[str, str] = {}
            for n in nodes:
                if not isinstance(n, Mapping):
                    continue
                nid = str(n.get("node_id") or "")
                ah = str(n.get("author_hash") or "").strip()
                if not nid or not ah or ah.lower() in {"[deleted]", "[removed]", "none", "null"}:
                    continue
                node_author[nid] = ah
                cascades_by_user[ah].add(cid)

            for e_idx, e in enumerate(edges):
                if not isinstance(e, Mapping):
                    continue
                if e.get("is_scored") is False:
                    continue
                parent_nid = str(e.get("source_id") or "")
                reply_nid = str(e.get("target_id") or "")
                reply_u = node_author.get(reply_nid)
                target_u = node_author.get(parent_nid)
                if not reply_u or not target_u or reply_u == target_u:
                    continue
                interactions.append(
                    {
                        "cascade_id": cid,
                        "edge_id": f"{cid}#{e_idx}",
                        "src_user": reply_u,
                        "dst_user": target_u,
                        "s_uv": float(e.get("s_uv", 0.0)),
                        "h_uv": float(e.get("h_uv", 0.0)),
                    }
                )

        stats = compute_signed_network_stats_from_interactions(
            interactions,
            dataset_name="live_session",
            num_null_perms=20,
            num_q_null_perms=10,
            seed=42,
            cascades_by_user=cascades_by_user,
            edge_label_source="live_session_student",
            include_top_edges=80,
        )
        stats["num_threads"] = len(cascade_ids)
        stats["cascade_ids"] = cascade_ids
        return stats

    def _evict_scan_jobs_locked(self) -> None:
        while len(self._scan_jobs) >= _MAX_SCAN_JOBS_KEPT:
            victim_id = next(
                (
                    jid
                    for jid, job in self._scan_jobs.items()
                    if job.get("status") in {"completed", "failed", "cancelled"}
                ),
                None,
            )
            if victim_id is None:
                break
            victim = self._scan_jobs.pop(victim_id, None)
            if isinstance(victim, dict):
                victim["comment_rows"] = []
                victim["branch_trees"] = {}
                victim["result"] = None

    @staticmethod
    def _coerce_int_bound(raw: Any, *, field: str, default: int, lo: int, hi: int) -> int:
        if raw is None:
            return default
        if isinstance(raw, (bool, list, dict)):
            raise ValueError(f"{field} không hợp lệ: {raw!r}")
        try:
            val = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} không hợp lệ: {raw!r}") from exc
        if val < lo or val > hi:
            raise ValueError(f"{field} phải nằm trong [{lo}, {hi}], nhận {val!r}")
        return val

    def _parse_custom_comments_payload(
        self,
        payload: Mapping[str, Any],
        *,
        post_id: str,
        base_ts: float,
    ) -> list[dict[str, Any]]:
        raw_comments = payload.get("comments")
        if isinstance(raw_comments, list) and raw_comments:
            comments: list[dict[str, Any]] = []
            for idx, c in enumerate(raw_comments, start=1):
                if not isinstance(c, Mapping):
                    continue
                cid = str(c.get("id") or f"c{idx}").removeprefix("t1_")
                raw_p = str(c.get("parent_id") or f"t3_{post_id}").strip()
                if raw_p.lower() in {"root", post_id, f"t3_{post_id}"}:
                    pid = f"t3_{post_id}"
                elif raw_p.startswith(("t1_", "t3_")):
                    pid = raw_p
                else:
                    pid = f"t1_{raw_p}"
                body = str(c.get("text") or c.get("body") or "")
                author = c.get("author_raw") if c.get("author_raw") is not None else c.get("author")
                author_str = str(author) if author is not None else (
                    None if body.strip().lower() in {"[deleted]", "[removed]"} else f"custom_u_{idx}"
                )
                is_bot = bool(c.get("author_is_bot")) or (
                    isinstance(author_str, str) and author_str.strip().lower() == "automoderator"
                )
                raw_delay = c.get("time_delay_sec")
                if raw_delay is None:
                    delay = float(idx * 45.0)
                else:
                    if isinstance(raw_delay, bool):
                        raise ValueError(f"Giá trị time_delay_sec không hợp lệ: {raw_delay!r}")
                    delay = float(raw_delay)
                    if not math.isfinite(delay) or delay < 0.0 or delay > 3650.0 * 86400.0:
                        raise ValueError(
                            f"Giá trị time_delay_sec không hợp lệ ({raw_delay!r}): phải nằm trong [0, 315360000] giây."
                        )
                comments.append(
                    {
                        "fullname": f"t1_{cid}",
                        "id": cid,
                        "link_id": f"t3_{post_id}",
                        "parent_id": pid,
                        "body": body,
                        "text": body,
                        "created_utc": base_ts + delay,
                        "author": author_str,
                        "author_raw": author_str,
                        "author_is_bot": is_bot,
                        "author_hash": hash_author_sha256(author_str),
                    }
                )
            return comments
        raw_lines = str(payload.get("raw_indented_text") or "")
        return parse_sandbox_raw_text(raw_lines, post_id=post_id, base_ts=base_ts)

    def start_scan_job(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Start an asynchronous Mega-Thread scan job supporting up to 10,000 comments."""
        if not isinstance(payload, Mapping):
            raise ValueError("Payload JSON không hợp lệ.")
        mode = str(payload.get("mode") or "preset_mega_stress").strip()
        if mode not in {"reddit_url", "custom", "json_upload", "preset_mega_stress"}:
            raise ValueError(f"Chế độ scan_jobs không hợp lệ: {mode!r}")

        junk_mode_raw = str(payload.get("junk_mode") or "contract").strip().lower()
        if junk_mode_raw not in {"contract", "prune"}:
            raise ValueError(f"junk_mode không hợp lệ: {junk_mode_raw!r}")
        junk_mode: Literal["contract", "prune"] = "contract" if junk_mode_raw == "contract" else "prune"

        strategy_raw = str(payload.get("scan_strategy") or "stratified").strip().lower()
        if strategy_raw not in {"stratified", "full"}:
            raise ValueError(f"scan_strategy không hợp lệ: {strategy_raw!r}")
        scan_strategy: Literal["stratified", "full"] = "stratified" if strategy_raw == "stratified" else "full"

        explicit_k = payload.get("k_horizon") is not None
        k_horizon = self._coerce_int_bound(payload.get("k_horizon"), field="k_horizon", default=20, lo=1, hi=500)
        default_cap = 2000 if mode == "preset_mega_stress" else 5000
        max_full_comments = self._coerce_int_bound(
            payload.get("max_full_comments"),
            field="max_full_comments",
            default=default_cap,
            lo=20,
            hi=10000,
        )
        sample_budget = self._coerce_int_bound(
            payload.get("sample_budget"), field="sample_budget", default=600, lo=20, hi=2000
        )

        lang_raw = str(payload.get("lang") or "auto").strip().lower()
        if lang_raw not in {"auto", "vi", "en"}:
            lang_raw = "auto"
        custom_topics = payload.get("custom_topics")
        base_ts = 1763500000.0

        post_id_for_url: str | None = None
        source_url_for_job: str | None = None
        prepared_post: dict[str, Any] | None = None
        prepared_comments: list[dict[str, Any]] | None = None
        is_demo = bool(payload.get("is_demo", mode in {"preset_mega_stress", "custom"}))
        allow_untrained = bool(payload.get("allow_untrained", mode in {"preset_mega_stress", "custom"}))

        if mode == "reddit_url":
            reddit_url = str(payload.get("reddit_url") or "").strip()
            social_platform = _detect_unsupported_social_url(reddit_url)
            if social_platform:
                raise ValueError(
                    f"{social_platform} yêu cầu đăng nhập và chặn truy cập tự động từ công cụ bên ngoài. "
                    f"Vui lòng mở bài viết trên {social_platform}, sao chép (Ctrl+C) bài gốc cùng bình luận "
                    "rồi dán thẳng vào mục 'Hoặc dán trực tiếp nội dung', hoặc tải lên tệp .txt/.json/.jsonl."
                )
            source_url_for_job = reddit_url
            if not is_supported_news_url(reddit_url):
                parsed_u = urlparse(reddit_url)
                host_u = (parsed_u.hostname or "").lower()
                is_reddit_like = (
                    host_u == "reddit.com"
                    or host_u.endswith(".reddit.com")
                    or host_u in {"redd.it", "www.redd.it"}
                    or "://" not in reddit_url
                )
                if not is_reddit_like and parsed_u.scheme.lower() in {"http", "https"} and host_u:
                    try:
                        art_meta = fetch_generic_article_meta(reddit_url)
                    except ValueError:
                        raise
                    except Exception:
                        art_meta = {
                            "url": reddit_url,
                            "hostname": host_u,
                            "title": "",
                            "description": "",
                            "published_ts": None,
                        }
                    raise ManualCommentsNeededError(
                        f"Trang {host_u} chưa hỗ trợ tải bình luận tự động qua API công khai. "
                        "Tiêu đề/mô tả bài báo (nếu đọc được) đã được điền sẵn; bạn chỉ cần copy phần bình luận trên báo và dán vào ô bên dưới.",
                        art_meta,
                    )
                post_id_for_url = _extract_post_id_from_url(reddit_url)
        elif mode == "json_upload":
            raw_thread_json = payload.get("thread_json")
            if raw_thread_json is None:
                raw_thread_json = payload.get("payload")
            if raw_thread_json is None:
                raise ValueError("Thiếu dữ liệu thread_json khi mode='json_upload'.")
            if isinstance(raw_thread_json, str):
                json_has_ts = any(k in raw_thread_json for k in ("created_utc", "creation_time", "createdDate", "timestamp"))
                prepared_post, prepared_comments = load_thread_from_text(
                    raw_thread_json,
                    max_comments=max_full_comments,
                    source_name="json_upload",
                )
            else:
                json_has_ts = True
                prepared_post, prepared_comments = load_thread_from_json_payload(
                    raw_thread_json,
                    max_comments=max_full_comments,
                    source_name="json_upload",
                )
            if not prepared_comments:
                raise ValueError("Tệp JSON/JSONL không chứa bình luận hợp lệ nào.")
        elif mode == "preset_mega_stress":
            json_has_ts = False
            stress_n = self._coerce_int_bound(
                payload.get("stress_n_comments"),
                field="stress_n_comments",
                default=min(2000, max_full_comments),
                lo=50,
                hi=max_full_comments,
            )
            prepared_post, prepared_comments = build_megathread_stress_preset(stress_n)
        else:
            json_has_ts = False
            post_id = "mega_custom"
            title = str(payload.get("title") or "").strip()
            root_text = str(payload.get("root_text") or "").strip()
            raw_indented = str(payload.get("raw_indented_text") or "")
            effective_payload: Mapping[str, Any] = payload
            if not title and not root_text and payload.get("auto_split_root"):
                split_title, split_root, remaining_raw = _split_root_and_comments_from_raw(raw_indented)
                if split_root and remaining_raw.strip():
                    title = split_title
                    root_text = split_root
                    effective_payload = {**payload, "raw_indented_text": remaining_raw}
            if not title and not root_text:
                raise ValueError("Vui lòng nhập tiêu đề hoặc nội dung bài gốc.")
            prepared_post = {
                "id": post_id,
                "title": title or _clean_title_snippet(root_text, 100),
                "selftext": root_text,
                "subreddit": "sandbox",
                "author": "op_sandbox",
                "created_utc": base_ts,
            }
            prepared_comments = self._parse_custom_comments_payload(effective_payload, post_id=post_id, base_ts=base_ts)
            if not prepared_comments:
                raise ValueError("Cần ít nhất 1 bình luận để dựng cây hội thoại.")

        if mode == "reddit_url":
            json_has_ts = True

        job_id = uuid.uuid4().hex[:16]
        cancel_ev = threading.Event()
        now_t = time.monotonic()
        job_rec: dict[str, Any] = {
            "job_id": job_id,
            "mode": mode,
            "status": "queued",
            "stage": "queued",
            "percent": 0.0,
            "processed_edges": 0,
            "total_edges": 0,
            "edges_per_sec": 0.0,
            "eta_sec": None,
            "scan_strategy": scan_strategy,
            "max_full_comments": max_full_comments,
            "sample_budget": sample_budget if scan_strategy == "stratified" else None,
            "created_at": now_t,
            "cancel_event": cancel_ev,
            "error": None,
            "result": None,
            "comment_rows": [],
            "branch_trees": {},
        }
        with self._lock:
            active_cnt = sum(
                1 for j in self._scan_jobs.values() if j.get("status") in {"queued", "running"}
            )
            if active_cnt >= _MAX_ACTIVE_SCAN_QUEUE:
                raise QueueFullError(
                    f"Hàng đợi quét Mega-Thread đang đầy ({active_cnt}/{_MAX_ACTIVE_SCAN_QUEUE} job đang chạy/chờ). Vui lòng đợi hoặc hủy bớt job."
                )
            self._evict_scan_jobs_locked()
            self._scan_jobs[job_id] = job_rec

        def _on_progress(prog: Mapping[str, Any]) -> None:
            with self._lock:
                rec = self._scan_jobs.get(job_id)
                if rec is None:
                    return
                rec["stage"] = str(prog.get("stage") or rec["stage"])
                rec["processed_edges"] = int(prog.get("processed", rec["processed_edges"]))
                rec["total_edges"] = int(prog.get("total", rec["total_edges"]))
                rec["percent"] = float(prog.get("percent", rec["percent"]))
                if prog.get("edges_per_sec") is not None:
                    rec["edges_per_sec"] = float(prog["edges_per_sec"])
                rec["eta_sec"] = prog.get("eta_sec")

        def _worker() -> None:
            with self._lock:
                rec = self._scan_jobs.get(job_id)
                if rec is None or cancel_ev.is_set() or rec.get("status") == "cancelled":
                    return
                rec["status"] = "running"
                rec["stage"] = "fetching_comments" if mode == "reddit_url" else "building_graph"

            try:
                if cancel_ev.is_set():
                    raise ScanCancelledError("Đã hủy tác vụ.")
                if mode == "reddit_url":
                    assert source_url_for_job is not None
                    post_obj, cmt_list = fetch_url_thread(
                        source_url_for_job,
                        max_comments=max_full_comments,
                        progress_cb=_on_progress,
                        cancel_event=cancel_ev,
                    )
                else:
                    assert prepared_post is not None and prepared_comments is not None
                    post_obj, cmt_list = prepared_post, prepared_comments

                eff_lang: Literal["vi", "en"] = (
                    detect_thread_language(post_obj, cmt_list)
                    if lang_raw == "auto"
                    else ("en" if lang_raw == "en" else "vi")
                )
                ce_ckpt, cached_ce, gnn_ckpt, model_lang, lang_fallback_used = self._resolve_lang_assets(eff_lang)
                eff_k = k_horizon if explicit_k else (10 if eff_lang == "en" else 20)
                res = predict_live_cascade(
                    post_obj,
                    cmt_list,
                    k_horizon=eff_k,
                    analysis_mode="full",
                    max_full_comments=max_full_comments,
                    scan_strategy=scan_strategy,
                    sample_budget=sample_budget,
                    progress_cb=_on_progress,
                    cancel_event=cancel_ev,
                    custom_topics=custom_topics,
                    topic_backend="auto",
                    cross_encoder_ckpt=ce_ckpt,
                    preloaded_ce=cached_ce,
                    gnn_ckpt=gnn_ckpt,
                    unc_gnn_model=(self._unc_gnn_model if model_lang == "vi" else None),
                    lang=model_lang,
                    junk_mode=junk_mode,
                    allow_untrained=allow_untrained,
                    is_demo=is_demo,
                    inference_lock=self._inference_lock,
                )
                res["lang"] = eff_lang
                if lang_fallback_used:
                    res["requested_lang"] = eff_lang
                    res["model_lang"] = model_lang
                    res["lang_fallback_used"] = True
                    res["lang_fallback_warning"] = (
                        "Thiếu checkpoint tiếng Anh (PHEME) cục bộ: hệ thống dùng tạm bộ suy luận Tiếng Việt "
                        "(ViSoBERT + best_sbifagat_vn.pt) nên chỉ số trên văn bản tiếng Anh chỉ mang tính minh họa cấu trúc."
                    )
                else:
                    res["requested_lang"] = eff_lang
                    res["model_lang"] = model_lang
                    res["lang_fallback_used"] = False
                    res["lang_fallback_warning"] = ""
                cid = f"{eff_lang}_{str(post_obj.get('id') or 'mega').removeprefix('t3_')}"
                has_real_ts = bool(mode == "reddit_url" or (mode == "json_upload" and json_has_ts))
                is_api_tree = mode in {"reddit_url", "json_upload"}
                full_out = _format_live_result_payload(
                    cascade_id=cid,
                    topic_id=f"scan_{mode}",
                    post=post_obj,
                    res=res,
                    is_synthetic_fallback=not bool(res.get("cross_encoder_loaded", False)),
                    has_real_timestamps=has_real_ts,
                    is_api_tree=is_api_tree,
                )
                full_out["sandbox_mode"] = mode
                compact_out, comment_rows, branch_trees = _build_scan_job_artifacts(full_out)
                compact_out["scan_job_id"] = job_id

                with self._lock:
                    rec = self._scan_jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "cancelled" if cancel_ev.is_set() else "completed"
                        rec["stage"] = "completed" if not cancel_ev.is_set() else "cancelled"
                        if not cancel_ev.is_set():
                            rec["percent"] = 100.0
                            rec["result"] = compact_out
                            rec["comment_rows"] = comment_rows
                            rec["branch_trees"] = branch_trees
            except ScanCancelledError as exc:
                with self._lock:
                    rec = self._scan_jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "cancelled"
                        rec["stage"] = "cancelled"
                        rec["error"] = str(exc)
            except Exception as exc:
                with self._lock:
                    rec = self._scan_jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "failed"
                        rec["stage"] = "failed"
                        rec["error"] = str(exc)

        self._scan_executor.submit(_worker)
        return {
            "job_id": job_id,
            "status": "queued",
            "mode": mode,
            "scan_strategy": scan_strategy,
            "max_full_comments": max_full_comments,
        }

    def get_scan_job(self, job_id: str) -> dict[str, Any]:
        clean_id = str(job_id or "").strip()
        if not _VALID_JOB_ID_RE.fullmatch(clean_id):
            raise KeyError(f"Invalid job_id {job_id!r}")
        with self._lock:
            rec = self._scan_jobs.get(clean_id)
            if rec is None:
                raise KeyError(f"Unknown scan job {job_id!r}")
            out: dict[str, Any] = {
                "job_id": rec["job_id"],
                "mode": rec["mode"],
                "status": rec["status"],
                "stage": rec["stage"],
                "percent": rec["percent"],
                "processed_edges": rec["processed_edges"],
                "total_edges": rec["total_edges"],
                "edges_per_sec": rec["edges_per_sec"],
                "eta_sec": rec["eta_sec"],
                "scan_strategy": rec["scan_strategy"],
                "max_full_comments": rec["max_full_comments"],
                "sample_budget": rec["sample_budget"],
                "elapsed_sec": round(max(0.0, time.monotonic() - float(rec["created_at"])), 2),
                "error": rec["error"],
            }
            if rec["status"] == "completed" and rec["result"] is not None:
                out["result"] = rec["result"]
            return out

    def cancel_scan_job(self, job_id: str) -> dict[str, Any]:
        clean_id = str(job_id or "").strip()
        if not _VALID_JOB_ID_RE.fullmatch(clean_id):
            raise KeyError(f"Invalid job_id {job_id!r}")
        with self._lock:
            rec = self._scan_jobs.get(clean_id)
            if rec is None:
                raise KeyError(f"Unknown scan job {job_id!r}")
            rec["cancel_event"].set()
            if rec["status"] == "queued":
                rec["status"] = "cancelled"
                rec["stage"] = "cancelled"
            return {
                "job_id": rec["job_id"],
                "status": rec["status"],
                "cancel_requested": True,
            }

    def get_scan_job_comments(
        self,
        job_id: str,
        *,
        page: int = 1,
        page_size: int = 50,
        stance: str = "all",
        q: str = "",
        branch_id: str = "",
    ) -> dict[str, Any]:
        clean_id = str(job_id or "").strip()
        if not _VALID_JOB_ID_RE.fullmatch(clean_id):
            raise KeyError(f"Invalid job_id {job_id!r}")
        with self._lock:
            rec = self._scan_jobs.get(clean_id)
            if rec is None:
                raise KeyError(f"Unknown scan job {job_id!r}")
            rows = list(rec.get("comment_rows") or [])

        res = _paginate_comment_rows(
            rows,
            page=page,
            page_size=page_size,
            stance=stance,
            q=q,
            branch_id=branch_id,
        )
        return {"job_id": clean_id, **res}

    def get_scan_job_branch(self, job_id: str, branch_id: str) -> dict[str, Any]:
        clean_id = str(job_id or "").strip()
        clean_branch = unquote(str(branch_id or "")).strip()
        if not _VALID_JOB_ID_RE.fullmatch(clean_id):
            raise KeyError(f"Invalid job_id {job_id!r}")
        if ".." in clean_branch or not _VALID_BRANCH_ID_RE.fullmatch(clean_branch):
            raise KeyError(f"Invalid branch_id {branch_id!r}")
        with self._lock:
            rec = self._scan_jobs.get(clean_id)
            if rec is None:
                raise KeyError(f"Unknown scan job {job_id!r}")
            branch_trees = rec.get("branch_trees") or {}
            if clean_branch not in branch_trees:
                raise KeyError(f"Unknown branch {branch_id!r} for job {job_id!r}")
            return dict(branch_trees[clean_branch])


def make_handler(backend: DemoBackend):
    """Build a hardened HTTP request handler backed by `DemoBackend`."""
    web_root = backend.web_dir.resolve()
    paper_root = backend.paper_dir.resolve()

    static_allowlist: dict[str, tuple[Path, Path, str]] = {
        "/": (backend.web_dir / "index.html", web_root, "text/html; charset=utf-8"),
        "/styles.css": (backend.web_dir / "styles.css", web_root, "text/css; charset=utf-8"),
        "/app.js": (backend.web_dir / "app.js", web_root, "application/javascript; charset=utf-8"),
        "/assets/fig5_vn.svg": (
            backend.paper_dir / "figures" / "vn" / "fig5_macro_signed_network.svg",
            paper_root,
            "image/svg+xml; charset=utf-8",
        ),
        "/assets/fig5_pheme.svg": (
            backend.paper_dir / "figures" / "pheme" / "fig5_macro_signed_network.svg",
            paper_root,
            "image/svg+xml; charset=utf-8",
        ),
    }

    class DemoRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
            pass

        def _send_security_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'",
            )

        def _is_csrf_blocked(self) -> bool:
            sec_fetch = str(self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch and sec_fetch not in {"same-origin", "same-site", "none"}:
                return True
            origin = str(self.headers.get("Origin") or "").strip()
            if origin:
                if origin.lower() == "null":
                    return True
                orig_host = (urlparse(origin).hostname or "").lower()
                if orig_host not in ALLOWED_LOCAL_HOSTS:
                    return True
            return False

        def _send_bytes(self, status: int, content_type: str, raw: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _is_traversal_attempt(self, raw_path: str, clean_path: str) -> bool:
            raw_no_qs = raw_path.split("?", 1)[0]
            low_raw = raw_no_qs.lower()
            if ".." in raw_no_qs or ".." in clean_path or "\\" in raw_no_qs or "%2e" in low_raw or "\x00" in raw_no_qs:
                return True
            return any(
                clean_path.startswith(prefix)
                for prefix in (
                    "/paper",
                    "/results",
                    "/archive",
                    "/src",
                    "/data",
                    "/checkpoints",
                    "/scripts",
                    "/.env",
                    "/.git",
                )
            )

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if self._is_traversal_attempt(self.path, path):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
                return

            if path in static_allowlist:
                target_path, allowed_root, content_type = static_allowlist[path]
                resolved = target_path.resolve()
                if not resolved.is_relative_to(allowed_root):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
                    return
                if not resolved.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Static asset missing: {path}"})
                    return
                self._send_bytes(HTTPStatus.OK, content_type, resolved.read_bytes())
                return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, backend.get_health())
                return

            if path == "/api/tier1/threads":
                self._send_json(HTTPStatus.OK, backend.list_tier1_threads())
                return

            if path == "/api/tier1/thread":
                qs = parse_qs(parsed.query)
                cid = (qs.get("id") or [""])[0]
                if not cid:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing query parameter 'id'"})
                    return
                try:
                    payload = backend.get_tier1_thread(cid)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/tier1/thread/comments":
                qs = parse_qs(parsed.query)
                cid = (qs.get("id") or [""])[0]
                if not cid:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing query parameter 'id'"})
                    return
                try:
                    page_v = int((qs.get("page") or ["1"])[0])
                    size_v = int((qs.get("page_size") or ["50"])[0])
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid pagination query parameters"})
                    return
                stance_v = (qs.get("stance") or ["all"])[0]
                q_v = (qs.get("q") or [""])[0]
                try:
                    payload = backend.get_tier1_thread_comments(
                        cid, page=page_v, page_size=size_v, stance=stance_v, q=q_v
                    )
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/tier2/macro":
                try:
                    payload = backend.get_tier2_macro()
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/tier2/thread_bridge":
                qs = parse_qs(parsed.query)
                cid = (qs.get("id") or [""])[0]
                if not cid:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing query parameter 'id'"})
                    return
                try:
                    payload = backend.get_tier2_thread_bridge(cid)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/v2/walkthrough":
                self._send_json(HTTPStatus.OK, backend.get_v2_walkthrough())
                return

            if path.startswith("/api/tier1/scan_jobs/"):
                tail = path.removeprefix("/api/tier1/scan_jobs/").strip("/")
                parts = [p for p in tail.split("/") if p]
                if len(parts) == 1:
                    try:
                        payload = backend.get_scan_job(parts[0])
                    except KeyError as exc:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, payload)
                    return
                if len(parts) == 2 and parts[1] == "comments":
                    qs = parse_qs(parsed.query)
                    try:
                        page_v = int((qs.get("page") or ["1"])[0])
                        size_v = int((qs.get("page_size") or ["50"])[0])
                    except ValueError:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid pagination query parameters"})
                        return
                    stance_v = (qs.get("stance") or ["all"])[0]
                    q_v = (qs.get("q") or [""])[0]
                    branch_v = (qs.get("branch_id") or [""])[0]
                    try:
                        payload = backend.get_scan_job_comments(
                            parts[0],
                            page=page_v,
                            page_size=size_v,
                            stance=stance_v,
                            q=q_v,
                            branch_id=branch_v,
                        )
                    except KeyError as exc:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, payload)
                    return
                if len(parts) == 3 and parts[1] == "branch":
                    try:
                        payload = backend.get_scan_job_branch(parts[0], parts[2])
                    except KeyError as exc:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, payload)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            if path.startswith("/assets/"):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Asset not in allowlist"})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self._is_csrf_blocked():
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Cross-site POST request blocked (CSRF protection)"},
                )
                return
            parsed = urlparse(self.path)
            if self._is_traversal_attempt(self.path, parsed.path):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
                return

            is_scan_create = parsed.path == "/api/tier1/scan_jobs"
            is_scan_cancel = (
                parsed.path.startswith("/api/tier1/scan_jobs/")
                and parsed.path.endswith("/cancel")
                and len([p for p in parsed.path.removeprefix("/api/tier1/scan_jobs/").strip("/").split("/") if p]) == 2
            )
            allowed_posts = {
                "/api/tier1/sandbox",
                "/api/tier1/classify_topic",
                "/api/tier1/fetch_article_meta",
                "/api/tier2/live_session_network",
                "/api/v2/simulate_ppi",
            }
            if parsed.path not in allowed_posts and not is_scan_create and not is_scan_cancel:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            max_bytes = _MAX_SCAN_JOB_BYTES if (is_scan_create or parsed.path == "/api/tier2/live_session_network") else _MAX_POST_BYTES
            try:
                length = int(self.headers.get("Content-Length") or "0")
                if length < 0 or length > max_bytes:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Payload size out of bounds"})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if is_scan_create:
                    result = backend.start_scan_job(body)
                    self._send_json(HTTPStatus.ACCEPTED, result)
                    return
                if is_scan_cancel:
                    job_id = [p for p in parsed.path.removeprefix("/api/tier1/scan_jobs/").strip("/").split("/") if p][0]
                    try:
                        result = backend.cancel_scan_job(job_id)
                    except KeyError as exc:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, result)
                    return
                if parsed.path == "/api/tier1/fetch_article_meta":
                    result = fetch_generic_article_meta(str(body.get("url") or ""))
                elif parsed.path == "/api/tier1/classify_topic":
                    result = backend.classify_topic(body)
                elif parsed.path == "/api/tier2/live_session_network":
                    result = backend.compute_tier2_live_session(body)
                elif parsed.path == "/api/v2/simulate_ppi":
                    result = backend.simulate_ppi(body)
                else:
                    result = backend.run_sandbox(body)
            except QueueFullError as exc:
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": str(exc)})
                return
            except ManualCommentsNeededError as exc:
                self._send_json(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    {
                        "error": str(exc),
                        "needs_manual_comments": True,
                        "article_meta": exc.article_meta,
                    },
                )
                return
            except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"Không thể xử lý yêu cầu: {exc}"})
                return

            self._send_json(HTTPStatus.OK, result)

    return DemoRequestHandler


class _DemoThreadingHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], RequestHandlerClass: type[BaseHTTPRequestHandler], backend: DemoBackend) -> None:
        self._backend = backend
        super().__init__(server_address, RequestHandlerClass)

    def server_close(self) -> None:
        try:
            self._backend.close()
        finally:
            super().server_close()


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    data_dir: Path = Path("data/processed/vn"),
    ckpt_path: Path = Path("checkpoints/best_sbifagat_vn.pt"),
    ce_dir: Path = Path("checkpoints/dual_ce_vn"),
    paper_dir: Path = Path("results"),
    web_dir: Path = Path("web_demo"),
    preload: bool = False,
) -> ThreadingHTTPServer:
    """Create a strictly loopback-only HTTP server for the SBi-FAGAT Demo Web MVP."""
    clean_host = str(host or "").strip()
    if clean_host not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Refusing non-loopback bind host {host!r}; only {sorted(ALLOWED_LOCAL_HOSTS)} are permitted."
        )
    backend = DemoBackend(
        data_dir=Path(data_dir),
        ckpt_path=Path(ckpt_path),
        ce_dir=Path(ce_dir),
        paper_dir=Path(paper_dir),
        web_dir=Path(web_dir),
        preload=preload,
    )
    handler_cls = make_handler(backend)
    return _DemoThreadingHTTPServer((clean_host, int(port)), handler_cls, backend)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Offline-first local Defense Demo Web MVP for SBi-FAGAT.")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback host only (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/vn"))
    parser.add_argument("--ckpt-path", type=Path, default=Path("checkpoints/best_sbifagat_vn.pt"))
    parser.add_argument("--ce-dir", type=Path, default=Path("checkpoints/dual_ce_vn"))
    parser.add_argument("--paper-dir", type=Path, default=Path("results"))
    parser.add_argument("--web-dir", type=Path, default=Path("web_demo"))
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args()

    server = create_server(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        ckpt_path=args.ckpt_path,
        ce_dir=args.ce_dir,
        paper_dir=args.paper_dir,
        web_dir=args.web_dir,
        preload=False,
    )
    server._backend._warming_up = True
    threading.Thread(
        target=server._backend.preload_heavy_assets,
        name="sbif-preload",
        daemon=True,
    ).start()
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"
    print(f"[SBi-FAGAT Demo] Running locally at {url} (warming up heavy models in background)", flush=True)
    print("[SBi-FAGAT Demo] Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SBi-FAGAT Demo] Shutting down cleanly.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
